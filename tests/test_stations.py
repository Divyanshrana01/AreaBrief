# os reads DATABASE_URL, psycopg talks to Postgres, pytest runs the tests.
import os

import psycopg
import pytest

# The tool we test, and the failure reply it should give.
from areabrief.schemas import ToolError
from areabrief.tools import stations

# A separate schema just for these tests, so the real rail_stations table is never touched.
SCHEMA = "test_stations"

# A tiny rail_stations table, the same shape as the real one.
CREATE_TABLE = f"""
CREATE TABLE {SCHEMA}.rail_stations (
    atco_code text PRIMARY KEY,
    name      text NOT NULL,
    easting   integer NOT NULL,
    northing  integer NOT NULL
)
"""

# Hand-placed stations around the point (1000, 1000), with easy distances.
SAMPLE_STATIONS = [
    ("9100A", "Alpha", 1300, 1400),  # 500 m away (300-400-500 triangle)
    ("9100B", "Bravo", 1000, 1100),  # 100 m away
    ("9100C", "Charlie", 4000, 1000),  # 3000 m away
    ("9100D", "Delta", 1000, 1250),  # 250 m away
]


# Build the tiny table before a test, point the tool at it, and clean up after.
@pytest.fixture
def sample_db(monkeypatch):
    url = os.environ.get("DATABASE_URL")
    if not url:
        pytest.skip("needs Postgres: run with uv run --env-file .env pytest")

    # Fresh schema and table, filled with the sample stations.
    with psycopg.connect(url, autocommit=True) as conn:
        conn.execute(f"DROP SCHEMA IF EXISTS {SCHEMA} CASCADE")
        conn.execute(f"CREATE SCHEMA {SCHEMA}")
        conn.execute(CREATE_TABLE)
        with conn.cursor() as cur:
            cur.executemany(
                f"INSERT INTO {SCHEMA}.rail_stations VALUES (%s, %s, %s, %s)",
                SAMPLE_STATIONS,
            )

    # Make the tool's connection look in our test schema first.
    def test_connection():
        return psycopg.connect(url, options=f"-c search_path={SCHEMA}")

    monkeypatch.setattr(stations, "get_connection", test_connection)

    yield

    # Remove the test schema, so nothing is left behind.
    with psycopg.connect(url, autocommit=True) as conn:
        conn.execute(f"DROP SCHEMA IF EXISTS {SCHEMA} CASCADE")


# Normal case: the 3 nearest, closest first, with the right distances.
def test_nearest_three(sample_db):
    result = stations.nearest_stations(1000, 1000, n=3)
    found = [(s.name, s.distance_m) for s in result.stations]
    assert found == [("Bravo", 100), ("Delta", 250), ("Alpha", 500)]


# Asking for 1 returns just the closest one.
def test_nearest_one(sample_db):
    result = stations.nearest_stations(1000, 1000, n=1)
    assert [s.name for s in result.stations] == ["Bravo"]


# Asking for more than exist returns all of them, without an error.
def test_more_than_available(sample_db):
    result = stations.nearest_stations(1000, 1000, n=10)
    assert len(result.stations) == 4


# n of 0, a negative one, or one above the limit is refused before any query.
@pytest.mark.parametrize("n", [0, -1, stations.MAX_STATIONS + 1])
def test_bad_n(n):
    result = stations.nearest_stations(1000, 1000, n=n)
    assert isinstance(result, ToolError)


# If the database fails, the tool returns a ToolError instead of crashing.
def test_database_failure(monkeypatch):
    def broken_connection():
        raise psycopg.OperationalError("database is down")

    monkeypatch.setattr(stations, "get_connection", broken_connection)

    result = stations.nearest_stations(1000, 1000)
    assert isinstance(result, ToolError)
    assert "database is down" in result.error
