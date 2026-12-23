"""Download Geolytix Retail Points (UK supermarkets and convenience stores) and load them.

Run: uv run --env-file .env python scripts/load_geolytix.py
"""

# csv reads the data, io and zipfile read it straight out of the zip, time measures the load.
import csv
import io
import time
import zipfile
from pathlib import Path

# httpx downloads the file, get_connection opens our Postgres.
import httpx

from areabrief.db import get_connection

# Geolytix publishes the data as a zip on Google Drive. Licence: open data (CC0 per the
# README, plus Geolytix's open licence PDF), free to use with attribution.
URL = (
    "https://drive.usercontent.google.com/download"
    "?id=1B8M7m86rQg2sx2TsHhFa2d-x-dZ1DbSy&export=download&confirm=t"
)
# Raw downloads go here. The folder is in .gitignore, so it is never committed.
PATH = Path("data") / "geolytix" / "retailpoints.zip"

# The table. Only what the tool needs: who the store is, and where.
CREATE_TABLE = """
CREATE TABLE IF NOT EXISTS grocery_stores (
    store_id   text PRIMARY KEY,
    retailer   text NOT NULL,
    fascia     text,
    store_name text NOT NULL,
    postcode   text,
    size_band  text,
    easting    integer NOT NULL,
    northing   integer NOT NULL
)
"""


# Download the zip into data/geolytix/, unless we already have it.
def download() -> None:
    if PATH.exists():
        print("already downloaded")
        return
    print("downloading Geolytix Retail Points")
    # Write to a ".part" file first, and rename it only when the download finished.
    part = PATH.with_suffix(".part")
    with httpx.stream("GET", URL, follow_redirects=True, timeout=60) as reply:
        reply.raise_for_status()
        with part.open("wb") as file:
            for chunk in reply.iter_bytes():
                file.write(chunk)
    part.rename(PATH)


# Read the stores from the CSV inside the zip, as rows for our table.
def read_stores() -> list[tuple]:
    with zipfile.ZipFile(PATH) as archive:
        # The zip also holds a PDF guide, a licence and other formats. Pick the data CSV.
        names = [n for n in archive.namelist() if n.endswith(".csv") and "retailpoints" in n]
        if len(names) != 1:
            raise RuntimeError(f"expected one retail points CSV in the zip, found {names}")
        print(f"reading {names[0]}")

        stores = []
        with archive.open(names[0]) as raw:
            for row in csv.DictReader(io.TextIOWrapper(raw, encoding="utf-8-sig", newline="")):
                # A store without a location cannot be measured, so skip it.
                if not row["bng_e"] or not row["bng_n"]:
                    continue
                stores.append(
                    (
                        row["id"],
                        row["retailer"],
                        row["fascia"] or None,
                        row["store_name"],
                        row["postcode"] or None,
                        row["size_band"] or None,
                        # Coordinates come with decimals; whole metres are plenty.
                        round(float(row["bng_e"])),
                        round(float(row["bng_n"])),
                    )
                )
    return stores


def main() -> None:
    start = time.time()
    PATH.parent.mkdir(parents=True, exist_ok=True)
    download()
    stores = read_stores()

    # One connection for the whole load. Leaving the "with" block saves (commits) it all.
    with get_connection() as conn:
        conn.execute(CREATE_TABLE)
        # Empty the table first, so running the script twice does not double the rows.
        conn.execute("TRUNCATE grocery_stores")
        # About 19,000 rows, so a plain insert is quick enough. No index needed:
        # checking every store's distance is fast at this size.
        with conn.cursor() as cur:
            cur.executemany(
                "INSERT INTO grocery_stores VALUES (%s, %s, %s, %s, %s, %s, %s, %s)", stores
            )

    print(f"done: {len(stores):,} stores, {time.time() - start:.0f}s")


# Run main() only when this file is started directly.
if __name__ == "__main__":
    main()
