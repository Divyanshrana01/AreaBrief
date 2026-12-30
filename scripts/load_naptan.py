"""Download NaPTAN (every public transport stop in Great Britain) and load the rail stations, bus stops and tram stops.

Run: uv run --env-file .env python scripts/load_naptan.py
"""

# csv reads the file, time measures the load, Path handles file paths.
import csv
import time
from collections.abc import Iterator
from pathlib import Path

# httpx downloads the file, get_connection opens our Postgres.
import httpx

from areabrief.db import get_connection

# DfT's NaPTAN download: all stops (bus, rail, tram, ferry...) as one CSV.
URL = "https://naptan.api.dft.gov.uk/v1/access-nodes?dataFormat=csv"
# Raw downloads go here. The folder is in .gitignore, so it is never committed.
PATH = Path("data") / "naptan-stops.csv"

# In NaPTAN, "RLY" is the stop type for a railway station (one row per station).
# Other rail types like "RSE" (station entrances) are left out, so each station appears once.
RAIL_STATION = "RLY"

# The table. Only what the tool needs: an id, a name and a location.
CREATE_TABLE = """
CREATE TABLE IF NOT EXISTS rail_stations (
    atco_code text PRIMARY KEY,
    name      text NOT NULL,
    easting   integer NOT NULL,
    northing  integer NOT NULL
)
"""

# Bus stops ("BCT") and the stands of bus stations ("BCS"). A stop can be marked with a pole, or only be known by custom.
# Stretches of road where any bus stops for you are not stops, so they are left out.
BUS_STOP, BUS_STATION, REAL_STOPS = "BCT", "BCS", ("MKD", "CUS")
# "MET" is one stop of a tram, metro or underground line. Letters 5 to 8 of its code say which system it belongs to.
# Steam railways for visitors have a code too, and nobody travels to university on those, so only cities are kept.
TRAM_STOP = "MET"
CITIES = {"ZZ" + letters for letters in ("LU", "NE", "DL", "CR", "MA", "SY", "TW", "WM", "NO", "BP", "ED", "GL")}
CREATE_STOPS = """
CREATE TABLE IF NOT EXISTS transport_stops (
    atco_code text PRIMARY KEY,
    name      text NOT NULL,
    kind      text NOT NULL,  -- bus or tram
    easting   integer NOT NULL,
    northing  integer NOT NULL
)
"""


# Download the file into data/, unless we already have it.
def download() -> None:
    if PATH.exists():
        print("already downloaded")
        return
    print(f"downloading {URL}")
    # Write to a ".part" file first, and rename it only when the download finished.
    part = PATH.with_suffix(".part")
    with httpx.stream("GET", URL, follow_redirects=True, timeout=60) as reply:
        reply.raise_for_status()
        with part.open("wb") as file:
            for chunk in reply.iter_bytes():
                file.write(chunk)
    part.rename(PATH)


# Pick out active rail stations as (atco_code, name, easting, northing).
def read_stations() -> list[tuple]:
    stations = []
    with PATH.open(newline="", encoding="utf-8-sig") as file:
        for row in csv.DictReader(file):
            # Keep only railway stations that are still in use.
            if row["StopType"] != RAIL_STATION or row["Status"] != "active":
                continue
            # A station without a location cannot be measured, so skip it.
            if not row["Easting"].isdigit() or not row["Northing"].isdigit():
                continue
            stations.append(
                (row["ATCOCode"], row["CommonName"], int(row["Easting"]), int(row["Northing"]))
            )
    return stations


# Pick out active bus and tram stops as (atco_code, name, kind, easting, northing).
def read_stops() -> Iterator[tuple]:
    with PATH.open(newline="", encoding="utf-8-sig") as file:
        for row in csv.DictReader(file):
            if row["Status"] != "active" or not (row["Easting"].isdigit() and row["Northing"].isdigit()):
                continue
            is_bus = row["StopType"] == BUS_STATION or (row["StopType"] == BUS_STOP and row["BusStopType"] in REAL_STOPS)
            is_tram = row["StopType"] == TRAM_STOP and row["ATCOCode"][4:8] in CITIES
            if is_bus or is_tram:
                yield row["ATCOCode"], row["CommonName"], "bus" if is_bus else "tram", int(row["Easting"]), int(row["Northing"])


def main() -> None:
    start = time.time()
    PATH.parent.mkdir(exist_ok=True)
    download()
    stations = read_stations()

    # One connection for the whole load. Leaving the "with" block saves (commits) it all.
    with get_connection() as conn:
        conn.execute(CREATE_TABLE)
        # Empty the table first, so running the script twice does not double the rows.
        conn.execute("TRUNCATE rail_stations")
        # Only about 2,700 rows, so a plain insert is quick enough. No index needed:
        # checking every station's distance is fast at this size.
        with conn.cursor() as cur:
            cur.executemany("INSERT INTO rail_stations VALUES (%s, %s, %s, %s)", stations)

        conn.execute(CREATE_STOPS)
        conn.execute("TRUNCATE transport_stops")
        # There are over 360,000 stops, so they go in with COPY, which is much faster than one insert for each.
        with conn.cursor() as cur, cur.copy("COPY transport_stops FROM STDIN") as copy:
            for stop in read_stops():
                copy.write_row(stop)
        # The look-up asks for one kind of stop in a square around a point.
        conn.execute("CREATE INDEX IF NOT EXISTS transport_stops_place_idx ON transport_stops (kind, easting, northing)")
        counts = conn.execute("SELECT kind, count(*) FROM transport_stops GROUP BY kind ORDER BY kind").fetchall()

    print(f"done: {len(stations):,} active rail stations, {', '.join(f'{count:,} {kind} stops' for kind, count in counts)}, {time.time() - start:.0f}s")


# Run main() only when this file is started directly.
if __name__ == "__main__":
    main()
