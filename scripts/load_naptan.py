"""Download NaPTAN (every public transport stop in Great Britain) and load the rail stations.

Run: uv run --env-file .env python scripts/load_naptan.py
"""

# csv reads the file, time measures the load, Path handles file paths.
import csv
import time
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

    print(f"done: {len(stations):,} active rail stations, {time.time() - start:.0f}s")


# Run main() only when this file is started directly.
if __name__ == "__main__":
    main()
