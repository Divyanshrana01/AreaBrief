"""Load which house numbers have which postcode, for the streets of England and Wales, into Postgres.

Blocks of flats that have a name are in the same table, with their name in the place of the street and without numbers.
The addresses come from the Price Paid files, and the place of each postcode from OS Code-Point Open.
Prices and dates are left out on purpose, so this table cannot say what a house was sold for.

Run: uv run --env-file .env python scripts/load_streets.py
"""

# csv and io read the files, re finds the numbers, time measures the load, zipfile opens the download.
import csv
import io
import re
import time
import zipfile
from pathlib import Path

# httpx downloads the postcodes, load_price_paid has the yearly files.
import httpx
from load_price_paid import DATA_DIR, YEARS, download

from areabrief.db import get_connection
from areabrief.whereabouts import street_name, telling

# Every postcode in Great Britain with its place on the map grid. A free download that needs no key.
POSTCODES_URL = "https://api.os.uk/downloads/v1/products/CodePointOpen/downloads?area=GB&format=CSV&redirect"

# Words that do not tell one block of flats from another.
NO_NAME = {"above", "annexe", "block", "building", "bungalow", "chalet", "cottage", "floor", "garage", "land", "level", "over", "phase", "plot", "plots", "rear", "shop",
           "site", "unit", "units"}

# One row for each postcode of a street. The key starts with the street, so finding a street is fast.
CREATE_TABLE = """
CREATE TABLE IF NOT EXISTS street_numbers (
    street   text NOT NULL,
    postcode text NOT NULL,
    town     text NOT NULL,
    easting  integer NOT NULL,
    northing integer NOT NULL,
    numbers  integer[] NOT NULL,
    PRIMARY KEY (street, postcode)
)
"""


# Download the postcodes, unless we already have them.
def download_postcodes() -> Path:
    path = DATA_DIR / "codepo_gb.zip"
    if not path.exists():
        reply = httpx.get(POSTCODES_URL, follow_redirects=True, timeout=120)
        reply.raise_for_status()
        path.write_bytes(reply.content)
    return path


# Where each postcode is. The file has one table for each area, like "ch.csv". Its columns: 0 postcode, 2 easting, 3 northing.
# It writes postcodes with a fixed width, so they are compared without spaces.
def read_postcodes(path: Path) -> dict[str, tuple[int, int]]:
    places = {}
    with zipfile.ZipFile(path) as folder:
        for name in folder.namelist():
            if name.startswith("Data/CSV/") and name.endswith(".csv"):
                with folder.open(name) as file:
                    for row in csv.reader(io.TextIOWrapper(file, "utf-8")):
                        places[row[0].replace(" ", "")] = (int(row[2]), int(row[3]))
    return places


# The house numbers in the first line of an address: "47B" gives 47, and "THE COACH HOUSE, 18" gives 18. "ASPECT 14" is a name.
def house_numbers(paon: str) -> list[int]:
    last = paon.split(",")[-1].strip()
    return [int(number) for number in re.findall(r"\b(\d{1,5})[A-Z]?\b", last)] if last[:1].isdigit() else []


# The names of a building with flats in it, from the first line and the flat of an address. One house alone is left out.
def block_names(paon: str, saon: str) -> set[str]:
    names = set()
    for part in paon.split(","):
        # The flat can also stand in front of the name, like "B14 SAXTON" or "BLOCK 9 THE HICKING BUILDING".
        name = re.sub(r"^(BLOCK )?[A-Z]?\d+[A-Z]? (?=[A-Z])", "", part.strip())
        if saon or name != part.strip():
            # In "ASPECT 14" the number is a part of the name, and in "HALLMARK TOWER 6" it is a house number. Nobody can tell, so keep both.
            names |= {street_name(one) for one in (name, re.sub(r"( [\d-]+)+$", "", name)) if any(len(word) > 1 for word in telling(one) - NO_NAME)}
    return names


def main() -> None:
    start = time.time()
    DATA_DIR.mkdir(exist_ok=True)
    places = read_postcodes(download_postcodes())
    paths = [download(year) for year in YEARS]

    with get_connection() as conn:
        # Collect every house once in a table that is gone when we are done, then put the numbers of each postcode together.
        conn.execute("CREATE TEMP TABLE houses (street text, postcode text, town text, easting integer, northing integer, number integer) ON COMMIT DROP")
        with conn.cursor() as cur, cur.copy("COPY houses FROM STDIN") as copy:
            for path in paths:
                with path.open(newline="", encoding="utf-8") as file:
                    # CSV columns: 3 postcode, 7 house number or name, 8 flat, 9 street, 11 post town, 15 record status.
                    for row in csv.reader(file):
                        place, street = places.get(row[3].replace(" ", "")), street_name(row[9])
                        if row[15] == "A" and place:
                            for name, number in [*((street, number) for number in house_numbers(row[7]) if street), *((name, None) for name in block_names(row[7], row[8]))]:
                                copy.write_row((name, row[3], row[11], *place, number))
        conn.execute("DROP TABLE IF EXISTS street_numbers")
        conn.execute(CREATE_TABLE)
        # The town is the one written most often, because a few rows have a typing mistake.
        conn.execute("INSERT INTO street_numbers SELECT street, postcode, mode() WITHIN GROUP (ORDER BY town), min(easting), min(northing),"
                     " coalesce(array_agg(DISTINCT number) FILTER (WHERE number IS NOT NULL), '{}') FROM houses GROUP BY street, postcode")
        count, blocks, streets, numbers = conn.execute("SELECT count(*), count(*) FILTER (WHERE numbers = '{}'), count(DISTINCT street), sum(cardinality(numbers)) FROM street_numbers").fetchone()
        size = conn.execute("SELECT pg_size_pretty(pg_total_relation_size('street_numbers'))").fetchone()[0]
    print(f"{count:,} rows, {blocks:,} of them for blocks of flats, {streets:,} names, {numbers:,} house numbers, {size}, {time.time() - start:.0f} s")


if __name__ == "__main__":
    main()
