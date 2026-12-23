# os reads DATABASE_URL, psycopg talks to Postgres, pytest runs the tests.
import os

import psycopg
import pytest

# The tool we test, and the failure reply it should give.
from areabrief.schemas import ToolError
from areabrief.tools import groceries

# A separate schema just for these tests, so the real grocery_stores table is never touched.
SCHEMA = "test_groceries"

# A tiny grocery_stores table, the same shape as the real one.
CREATE_TABLE = f"""
CREATE TABLE {SCHEMA}.grocery_stores (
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

# Hand-placed stores around the point (1000, 1000). We search with radius 500.
SAMPLE_STORES = [
    ("1", "Tesco", "Tesco Express", "Tesco Near", None, None, 1000, 1100),  # 100 m
    ("2", "Aldi", "Aldi", "Aldi Mid", None, None, 1300, 1400),  # 500 m, exactly on the edge
    ("3", "Co-op", None, "Co-op Close", None, None, 1030, 1040),  # 50 m
    ("4", "Lidl", "Lidl", "Lidl Far", None, None, 2000, 1000),  # 1000 m: outside
]


# Build the tiny table before a test, point the tool at it, and clean up after.
@pytest.fixture
def sample_db(monkeypatch):
    url = os.environ.get("DATABASE_URL")
    if not url:
        pytest.skip("needs Postgres: run with uv run --env-file .env pytest")

    # Fresh schema and table, filled with the sample stores.
    with psycopg.connect(url, autocommit=True) as conn:
        conn.execute(f"DROP SCHEMA IF EXISTS {SCHEMA} CASCADE")
        conn.execute(f"CREATE SCHEMA {SCHEMA}")
        conn.execute(CREATE_TABLE)
        with conn.cursor() as cur:
            cur.executemany(
                f"INSERT INTO {SCHEMA}.grocery_stores VALUES (%s, %s, %s, %s, %s, %s, %s, %s)",
                SAMPLE_STORES,
            )

    # Make the tool's connection look in our test schema first.
    def test_connection():
        return psycopg.connect(url, options=f"-c search_path={SCHEMA}")

    monkeypatch.setattr(groceries, "get_connection", test_connection)

    yield

    # Remove the test schema, so nothing is left behind.
    with psycopg.connect(url, autocommit=True) as conn:
        conn.execute(f"DROP SCHEMA IF EXISTS {SCHEMA} CASCADE")


# Normal case: stores inside the circle, nearest first. The edge store counts.
def test_stores_inside_radius(sample_db):
    result = groceries.nearby_groceries(1000, 1000, radius_m=500)

    assert result.total == 3
    found = [(s.store_name, s.distance_m) for s in result.stores]
    assert found == [("Co-op Close", 50), ("Tesco Near", 100), ("Aldi Mid", 500)]


# The list is cut to MAX_LISTED, but the total still counts every store.
def test_list_is_capped(sample_db, monkeypatch):
    monkeypatch.setattr(groceries, "MAX_LISTED", 2)
    result = groceries.nearby_groceries(1000, 1000, radius_m=500)

    assert result.total == 3
    assert len(result.stores) == 2


# Somewhere with no stores gives a total of 0 and an empty list, not an error.
def test_no_stores(sample_db):
    result = groceries.nearby_groceries(90000, 90000, radius_m=500)
    assert result.total == 0
    assert result.stores == []


# A radius of 0, a negative one, or one above the limit is refused before any query.
@pytest.mark.parametrize("radius", [0, -10, groceries.MAX_RADIUS_M + 1])
def test_bad_radius(radius):
    result = groceries.nearby_groceries(1000, 1000, radius_m=radius)
    assert isinstance(result, ToolError)


# If the database fails, the tool returns a ToolError instead of crashing.
def test_database_failure(monkeypatch):
    def broken_connection():
        raise psycopg.OperationalError("database is down")

    monkeypatch.setattr(groceries, "get_connection", broken_connection)

    result = groceries.nearby_groceries(1000, 1000)
    assert isinstance(result, ToolError)
    assert "database is down" in result.error
