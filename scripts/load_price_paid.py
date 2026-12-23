"""Download HM Land Registry Price Paid sales for 2021-2025 and load them into Postgres.

Run: uv run --env-file .env python scripts/load_price_paid.py
"""

# csv reads the files, time measures the load, Path handles file paths.
import csv
import time
from pathlib import Path

# httpx downloads the files, get_connection opens our Postgres.
import httpx

from areabrief.db import get_connection

# Where HM Land Registry keeps the yearly files.
BASE_URL = "http://prod1.publicdata.landregistry.gov.uk.s3-website-eu-west-1.amazonaws.com"
# The five full years we load.
YEARS = [2021, 2022, 2023, 2024, 2025]
# Raw downloads go here. The folder is in .gitignore, so they are never committed.
DATA_DIR = Path("data")

# The table. We keep only what the tools need, and skip the address columns.
CREATE_TABLE = """
CREATE TABLE IF NOT EXISTS price_paid (
    transaction_id  text PRIMARY KEY,
    price           integer NOT NULL,
    transfer_date   date NOT NULL,
    postcode        text,
    postcode_sector text,
    property_type   char(1),
    new_build       char(1),
    tenure          char(1),
    town            text,
    district        text,
    ppd_category    char(1)
)
"""

# COPY sends rows straight into Postgres. The column order must match to_record().
COPY_SQL = (
    "COPY price_paid (transaction_id, price, transfer_date, postcode, postcode_sector, "
    "property_type, new_build, tenure, town, district, ppd_category) FROM STDIN"
)


# Download one year's file into data/, unless we already have it.
def download(year: int) -> Path:
    path = DATA_DIR / f"pp-{year}.csv"
    if path.exists():
        print(f"{year}: already downloaded")
        return path

    url = f"{BASE_URL}/pp-{year}.csv"
    print(f"{year}: downloading {url}")
    # Write to a ".part" file first, and rename it only when the download finished.
    # So a broken download never looks like a complete file next time.
    part = path.with_suffix(".part")
    with httpx.stream("GET", url, follow_redirects=True, timeout=60) as reply:
        reply.raise_for_status()
        with part.open("wb") as file:
            for chunk in reply.iter_bytes():
                file.write(chunk)
    part.rename(path)
    return path


# "CH1 2HU" -> "CH1 2": the first part, a space, and the first character after it.
# Returns None when the postcode is empty or oddly shaped.
def postcode_sector(postcode: str) -> str | None:
    parts = postcode.split()
    if len(parts) != 2:
        return None
    return f"{parts[0]} {parts[1][0]}"


# Turn one CSV row into the values for our table, in COPY_SQL order.
# CSV columns: 0 id, 1 price, 2 date, 3 postcode, 4 property type, 5 new build,
# 6 tenure, 7-10 address (skipped), 11 town, 12 district, 13 county, 14 category.
def to_record(row: list[str]) -> tuple:
    postcode = row[3]
    return (
        row[0],
        int(row[1]),
        row[2][:10],  # "2025-05-14 00:00" -> "2025-05-14"
        postcode or None,
        postcode_sector(postcode),
        row[4],
        row[5],
        row[6],
        row[11],
        row[12],
        row[14],
    )


# Stream one file into the table. Returns how many rows were loaded and skipped.
def load_file(conn, path: Path) -> tuple[int, int]:
    loaded = skipped = 0
    with (
        path.open(newline="", encoding="utf-8") as file,
        conn.cursor() as cur,
        cur.copy(COPY_SQL) as copy,
    ):
        for row in csv.reader(file):
            # Column 15 is the record status. Keep only "A" (added) rows:
            # change and delete rows could repeat an id and break the load.
            if row[15] != "A":
                skipped += 1
                continue
            copy.write_row(to_record(row))
            loaded += 1
    return loaded, skipped


def main() -> None:
    start = time.time()

    # Download everything first, so the database is not kept waiting on the network.
    DATA_DIR.mkdir(exist_ok=True)
    paths = [download(year) for year in YEARS]

    # One connection for the whole load. Leaving the "with" block saves (commits) it all.
    with get_connection() as conn:
        conn.execute(CREATE_TABLE)
        # Empty the table first, so running the script twice does not double the rows.
        conn.execute("TRUNCATE price_paid")

        for year, path in zip(YEARS, paths, strict=True):
            loaded, skipped = load_file(conn, path)
            print(f"{year}: loaded {loaded:,} rows, skipped {skipped:,} non-'A' rows")

        # Index on postcode sector, so "all sales in CH1 2" is fast.
        # Built after loading, because that is quicker than updating it row by row.
        conn.execute(
            "CREATE INDEX IF NOT EXISTS price_paid_sector_idx ON price_paid (postcode_sector)"
        )

        # Numbers for the checkpoint: row count and table size.
        count = conn.execute("SELECT count(*) FROM price_paid").fetchone()[0]
        size = conn.execute(
            "SELECT pg_size_pretty(pg_total_relation_size('price_paid'))"
        ).fetchone()[0]

    print(f"done: {count:,} rows, table size {size}, {time.time() - start:.0f}s")


# Run main() only when this file is started directly.
if __name__ == "__main__":
    main()
