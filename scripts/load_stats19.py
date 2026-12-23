"""Download DfT STATS19 road collisions (last 5 published years) and load them into Postgres.

Run: uv run --env-file .env python scripts/load_stats19.py
"""

# csv reads the file, time measures the load, Path handles file paths.
import csv
import time
from collections import Counter
from pathlib import Path

# httpx downloads the file, get_connection opens our Postgres.
import httpx

from areabrief.db import get_connection

# DfT's ready-made file with the last 5 published years of collisions.
URL = (
    "https://data.dft.gov.uk/road-accidents-safety-data/"
    "dft-road-casualty-statistics-collision-last-5-years.csv"
)
# Raw downloads go here. The folder is in .gitignore, so it is never committed.
PATH = Path("data") / "stats19-collisions-last-5-years.csv"

# The table. We keep only what the tool needs: when, how bad, and where.
CREATE_TABLE = """
CREATE TABLE IF NOT EXISTS collisions (
    collision_index text PRIMARY KEY,
    collision_year  integer NOT NULL,
    collision_date  date NOT NULL,
    severity        smallint NOT NULL,
    easting         integer NOT NULL,
    northing        integer NOT NULL
)
"""

# COPY sends rows straight into Postgres. The column order must match to_record().
COPY_SQL = (
    "COPY collisions (collision_index, collision_year, collision_date, severity, "
    "easting, northing) FROM STDIN"
)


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


# Turn one CSV row into table values, or None if it has no usable location.
# The file has a header row, so we read columns by name, not by position.
def to_record(row: dict) -> tuple | None:
    easting = row["location_easting_osgr"]
    northing = row["location_northing_osgr"]
    # Some collisions have no recorded location. Without one, we cannot place them.
    if not easting.isdigit() or not northing.isdigit():
        return None
    # The date looks like "03/10/2024" (day/month/year). Postgres wants "2024-10-03".
    day, month, year = row["date"].split("/")
    return (
        row["collision_index"],
        int(row["collision_year"]),
        f"{year}-{month}-{day}",
        int(row["collision_severity"]),
        int(easting),
        int(northing),
    )


def main() -> None:
    start = time.time()
    PATH.parent.mkdir(exist_ok=True)
    download()

    loaded = skipped = 0
    # Counts per year and per severity, printed at the end as a sanity check.
    years: Counter = Counter()
    severities: Counter = Counter()

    # One connection for the whole load. Leaving the "with" block saves (commits) it all.
    with get_connection() as conn:
        conn.execute(CREATE_TABLE)
        # Empty the table first, so running the script twice does not double the rows.
        conn.execute("TRUNCATE collisions")

        # Stream every row into the table.
        with (
            PATH.open(newline="", encoding="utf-8-sig") as file,
            conn.cursor() as cur,
            cur.copy(COPY_SQL) as copy,
        ):
            for row in csv.DictReader(file):
                record = to_record(row)
                if record is None:
                    skipped += 1
                    continue
                copy.write_row(record)
                loaded += 1
                years[record[1]] += 1
                severities[record[3]] += 1

        # Index on location, so "collisions near this point" is fast.
        # Built after loading, because that is quicker than updating it row by row.
        conn.execute(
            "CREATE INDEX IF NOT EXISTS collisions_location_idx ON collisions (easting, northing)"
        )
        size = conn.execute(
            "SELECT pg_size_pretty(pg_total_relation_size('collisions'))"
        ).fetchone()[0]

    print(f"loaded {loaded:,} rows, skipped {skipped:,} with no location")
    print(f"per year: {dict(sorted(years.items()))}")
    print(f"per severity: {dict(sorted(severities.items()))}")
    print(f"done: table size {size}, {time.time() - start:.0f}s")


# Run main() only when this file is started directly.
if __name__ == "__main__":
    main()
