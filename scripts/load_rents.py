"""Download the official average private rents for each council area and load the newest month.

Run: uv run --env-file .env --with openpyxl python scripts/load_rents.py
openpyxl reads the Excel file. Only this script needs it, so it is not a dependency of the app.
"""

# time measures the load, Path handles file paths, get_connection opens our Postgres.
import time
from pathlib import Path

import httpx
import openpyxl

from areabrief.db import get_connection

# The Price Index of Private Rents, from the Office for National Statistics. A new file comes out each month, with its
# date in the address, so change RELEASE to load a newer one.
RELEASE = "16december2026"
NAME = "priceindexofprivaterentsukmonthlypricestatistics"
URL = f"https://www.ons.gov.uk/file?uri=/economy/inflationandpriceindices/datasets/{NAME}/{RELEASE}/{NAME}.xlsx"
PATH = Path("data") / f"ons-rents-{RELEASE}.xlsx"

# The columns we keep, by their name in the file.
COLUMNS = ["Area name", "Time period", "Rental price", "Rental price one bed", "Rental price two bed",
           "Rental price three bed", "Rental price four or more bed", "Annual change"]

CREATE_TABLE = """
CREATE TABLE IF NOT EXISTS average_rents (
    area        text PRIMARY KEY,
    month       date NOT NULL,
    any_size    integer,
    one_bed     integer,
    two_bed     integer,
    three_bed   integer,
    four_bed    integer,
    year_change numeric
)
"""


# Download the file into data/, unless we already have it.
def download() -> None:
    if PATH.exists():
        print("already downloaded")
        return
    print(f"downloading {URL}")
    reply = httpx.get(URL, follow_redirects=True, timeout=120)
    reply.raise_for_status()
    PATH.write_bytes(reply.content)


# The newest month for each area. A figure the file leaves out is written like "[x]", and becomes empty.
def read_rents() -> list[tuple]:
    rows = openpyxl.load_workbook(PATH, read_only=True)["Table 1"].iter_rows(values_only=True)
    head = next(row for row in rows if row[0] == "Time period")
    places = [head.index(name) for name in COLUMNS]
    newest: dict[str, tuple] = {}
    for row in rows:
        area, month, *figures = (row[place] for place in places)
        if area and (area not in newest or month > newest[area][1]):
            newest[area] = (area, month, *(one if isinstance(one, int | float) else None for one in figures))
    latest = max(row[1] for row in newest.values())
    return [row for row in newest.values() if row[1] == latest]


def main() -> None:
    start = time.time()
    PATH.parent.mkdir(exist_ok=True)
    download()
    rents = read_rents()
    # Leaving the "with" block saves it all. The table is emptied first, so running this twice is safe.
    with get_connection() as conn:
        conn.execute(CREATE_TABLE)
        conn.execute("TRUNCATE average_rents")
        with conn.cursor() as cur:
            cur.executemany("INSERT INTO average_rents VALUES (%s, %s, %s, %s, %s, %s, %s, %s)", rents)
    print(f"done: {len(rents):,} areas for {rents[0][1]:%B %Y}, {time.time() - start:.0f}s")


if __name__ == "__main__":
    main()
