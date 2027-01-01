# os reads DATABASE_URL, psycopg talks to Postgres, pytest runs the tests.
import os

import psycopg
import pytest

# The tool we test, and the failure reply it should give.
from areabrief.schemas import ToolError
from areabrief.tools import sale_prices

# A separate schema (a folder inside the database) just for these tests,
# so the real price_paid table is never touched.
SCHEMA = "test_sale_prices"

# A tiny price_paid table with only the columns the tool's query uses.
CREATE_TABLE = f"""
CREATE TABLE {SCHEMA}.price_paid (
    price           integer NOT NULL,
    transfer_date   date NOT NULL,
    postcode_sector text,
    property_type   char(1),
    ppd_category    char(1)
)
"""

# Hand-made sales, so we know the right answers in advance.
SAMPLE_SALES = [
    # Sector AB1 2, year 2024
    (100000, "2024-03-01", "AB1 2", "T", "A"),
    (200000, "2024-06-01", "AB1 2", "T", "A"),
    (300000, "2024-09-01", "AB1 2", "S", "A"),
    (900000, "2024-10-01", "AB1 2", "T", "B"),  # category B: must be left out
    # Sector AB1 2, year 2025
    (150000, "2025-02-01", "AB1 2", "F", "A"),
    (250000, "2025-05-01", "AB1 2", "D", "A"),
    # A different sector: must never show up for AB1 2
    (999999, "2024-01-01", "AB1 3", "T", "A"),
]


# Build the tiny table before a test, point the tool at it, and clean up after.
@pytest.fixture
def sample_db(monkeypatch):
    url = os.environ.get("DATABASE_URL")
    if not url:
        pytest.skip("needs Postgres: run with uv run --env-file .env pytest")

    # Fresh schema and table, filled with the sample sales.
    with psycopg.connect(url, autocommit=True) as conn:
        conn.execute(f"DROP SCHEMA IF EXISTS {SCHEMA} CASCADE")
        conn.execute(f"CREATE SCHEMA {SCHEMA}")
        conn.execute(CREATE_TABLE)
        with conn.cursor() as cur:
            cur.executemany(
                f"INSERT INTO {SCHEMA}.price_paid VALUES (%s, %s, %s, %s, %s)",
                SAMPLE_SALES,
            )

    # Make the tool's connection look in our test schema first,
    # so "price_paid" in its query means the tiny table.
    def test_connection():
        return psycopg.connect(url, options=f"-c search_path={SCHEMA}")

    monkeypatch.setattr(sale_prices, "get_connection", test_connection)

    yield

    # Remove the test schema, so nothing is left behind.
    with psycopg.connect(url, autocommit=True) as conn:
        conn.execute(f"DROP SCHEMA IF EXISTS {SCHEMA} CASCADE")


# Normal case: right count, median, min and max per year. Category B is ignored.
def test_yearly_stats(sample_db):
    result = sale_prices.get_sale_prices("AB1 2")

    assert [y.year for y in result.years] == [2024, 2025]
    y2024, y2025 = result.years
    # 2024: 100k, 200k, 300k. The 900k category B sale is left out.
    assert (y2024.sales, y2024.median, y2024.min, y2024.max) == (3, 200000, 100000, 300000)
    # 2025: 150k and 250k, so the median is halfway: 200k.
    assert (y2025.sales, y2025.median, y2025.min, y2025.max) == (2, 200000, 150000, 250000)


# Asking for one year returns only that year.
def test_year_filter(sample_db):
    result = sale_prices.get_sale_prices("AB1 2", years=[2025])
    assert [y.year for y in result.years] == [2025]


# Property type filter: terraced only (100k and 200k in 2024). Lowercase input works.
def test_property_type_filter(sample_db):
    result = sale_prices.get_sale_prices("AB1 2", property_type="t")

    assert result.property_type == "T"
    assert [y.year for y in result.years] == [2024]
    assert result.years[0].sales == 2
    assert result.years[0].median == 150000


# Messy input like "ab1 2 " is tidied to "AB1 2".
def test_messy_sector_input(sample_db):
    result = sale_prices.get_sale_prices("ab1 2 ")
    assert result.sector == "AB1 2"
    assert len(result.years) == 2


# A year that we have no records of must not look like a year without sales. "Last year" is such a year each January.
def test_a_year_without_records(sample_db):
    result = sale_prices.get_sale_prices("AB1 2", years=[2026])
    assert isinstance(result, ToolError)
    assert result.error == "We have no records for 2026. Our records are for 2021 to 2025."
    # If only some of the years are missing, the others still count.
    result = sale_prices.get_sale_prices("AB1 2", years=[2026, 2025, 2020])
    assert [y.year for y in result.years] == [2025]
    assert result.note.startswith("We have no records for 2020, 2026. Our records are for 2021 to 2025. Standard market sales only")
    # The same for a place with no sales at all, and for a place outside the records.
    assert "no records for 2026" in sale_prices.get_sale_prices("ZZ9 9", years=[2025, 2026]).note
    assert "no records for 2026" in sale_prices.get_sale_prices("EH1 1", years=[2025, 2026]).note


# The note says nothing about years if all of them are there.
def test_all_years_have_records(sample_db):
    assert "no records" not in sale_prices.get_sale_prices("AB1 2", years=[2021, 2025]).note


# An AI can write the years as text, or not as years at all. The first still works, and the second is an error instead of a crash.
def test_years_in_a_strange_form(sample_db):
    assert [y.year for y in sale_prices.get_sale_prices("AB1 2", years=["2024", 2025.0]).years] == [2024, 2025]
    for strange in (["last year"], 2024, [None]):
        assert isinstance(sale_prices.get_sale_prices("AB1 2", years=strange), ToolError)


# No years at all means every year, like leaving the setting out.
def test_an_empty_list_of_years(sample_db):
    assert sale_prices.get_sale_prices("AB1 2", years=[]) == sale_prices.get_sale_prices("AB1 2")


# A sector with no sales gives an empty list, not an error.
def test_no_sales(sample_db):
    result = sale_prices.get_sale_prices("ZZ9 9")
    assert result.years == []


# An empty result for Scotland or Northern Ireland says the data does not cover them.
# It stays a normal result, because the map also uses it. "GL" is Gloucester, not Glasgow.
@pytest.mark.parametrize(("sector", "outside"), [("EH1 1", True), ("g1 1", True), ("BT1 5", True),
                                                 ("GL1 1", False), ("ZZ9 9", False)])
def test_outside_coverage_is_explained(sample_db, sector, outside):
    result = sale_prices.get_sale_prices(sector)
    assert result.years == []
    assert ("does not cover Scotland" in result.note) == outside


# If the database fails, the tool returns a ToolError instead of crashing.
# This test needs no database at all.
def test_database_failure(monkeypatch):
    def broken_connection():
        raise psycopg.OperationalError("database is down")

    monkeypatch.setattr(sale_prices, "get_connection", broken_connection)

    result = sale_prices.get_sale_prices("AB1 2")
    assert isinstance(result, ToolError)
    assert "database is down" in result.error
