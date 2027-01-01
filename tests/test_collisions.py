# os reads DATABASE_URL, psycopg talks to Postgres, pytest runs the tests.
import os

import psycopg
import pytest

# The tool we test, and the failure reply it should give.
from areabrief.schemas import ToolError
from areabrief.tools import collisions

# A separate schema just for these tests, so the real collisions table is never touched.
SCHEMA = "test_collisions"

# A tiny collisions table with only the columns the tool's query uses.
CREATE_TABLE = f"""
CREATE TABLE {SCHEMA}.collisions (
    collision_year integer NOT NULL,
    severity       smallint NOT NULL,
    easting        integer NOT NULL,
    northing       integer NOT NULL
)
"""

# Hand-placed collisions around the point (1000, 1000). We search with radius 100.
# Severity: 1 fatal, 2 serious, 3 slight.
SAMPLE_COLLISIONS = [
    (2024, 3, 1000, 1000),  # right on the point: inside
    (2024, 3, 1060, 1080),  # exactly 100 m away (60-80-100 triangle): inside
    (2024, 2, 990, 995),    # very close: inside
    (2023, 1, 1010, 1000),  # 10 m away, a fatal one in 2023: inside
    (2024, 3, 1071, 1071),  # in the square box, but about 100.4 m away: outside
    (2024, 1, 1200, 1000),  # 200 m away, outside the box: outside
]


# Build the tiny table before a test, point the tool at it, and clean up after.
@pytest.fixture
def sample_db(monkeypatch):
    url = os.environ.get("DATABASE_URL")
    if not url:
        pytest.skip("needs Postgres: run with uv run --env-file .env pytest")

    # Fresh schema and table, filled with the sample collisions.
    with psycopg.connect(url, autocommit=True) as conn:
        conn.execute(f"DROP SCHEMA IF EXISTS {SCHEMA} CASCADE")
        conn.execute(f"CREATE SCHEMA {SCHEMA}")
        conn.execute(CREATE_TABLE)
        with conn.cursor() as cur:
            cur.executemany(
                f"INSERT INTO {SCHEMA}.collisions VALUES (%s, %s, %s, %s)",
                SAMPLE_COLLISIONS,
            )

    # Make the tool's connection look in our test schema first.
    def test_connection():
        return psycopg.connect(url, options=f"-c search_path={SCHEMA}")

    monkeypatch.setattr(collisions, "get_connection", test_connection)

    yield

    # Remove the test schema, so nothing is left behind.
    with psycopg.connect(url, autocommit=True) as conn:
        conn.execute(f"DROP SCHEMA IF EXISTS {SCHEMA} CASCADE")


# Normal case: only points inside the circle count, split by year and severity.
def test_counts_inside_circle(sample_db):
    result = collisions.get_collisions(1000, 1000, radius_m=100)

    assert [y.year for y in result.years] == [2023, 2024]
    y2023, y2024 = result.years
    assert (y2023.fatal, y2023.serious, y2023.slight, y2023.total) == (1, 0, 0, 1)
    # 2024: the centre and the exact-100 m point (slight), plus the serious one.
    # The box-corner point and the far point are left out.
    assert (y2024.fatal, y2024.serious, y2024.slight, y2024.total) == (0, 1, 2, 3)


# Asking for one year returns only that year.
def test_year_filter(sample_db):
    result = collisions.get_collisions(1000, 1000, radius_m=100, years=[2023])
    assert [y.year for y in result.years] == [2023]


# A year that we have no records of would look like a year without any crash: "0 in 2026" is a false figure, and good news.
def test_a_year_without_records(sample_db):
    result = collisions.get_collisions(1000, 1000, radius_m=100, years=[2026])
    assert isinstance(result, ToolError) and "We have no records for 2026." in result.error
    # If only some of the years are missing, the others still count, and the note says what is missing.
    result = collisions.get_collisions(1000, 1000, radius_m=100, years=[2023, 2024, 2026])
    assert result.total == 4 and result.note.startswith("We have no records for 2026.") and "straight-line" in result.note
    assert "no records" not in collisions.get_collisions(1000, 1000, radius_m=100, years=[2023]).note


# An AI can write the years as text, or not as years at all. The first still works, and the second is an error instead of a crash.
def test_years_in_a_strange_form(sample_db):
    assert collisions.get_collisions(1000, 1000, radius_m=100, years=["2024"]).total == 3
    assert isinstance(collisions.get_collisions(1000, 1000, radius_m=100, years=["last year"]), ToolError)


# No years at all means every year, like leaving the setting out.
def test_an_empty_list_of_years(sample_db):
    assert collisions.get_collisions(1000, 1000, radius_m=100, years=[]).total == 4


# A bigger radius reaches the far point too.
def test_bigger_radius(sample_db):
    result = collisions.get_collisions(1000, 1000, radius_m=250)
    assert sum(y.total for y in result.years) == 6
    assert result.total == 6
    assert result.total_fatal_or_serious == sum(y.fatal + y.serious for y in result.years)


# Somewhere with no collisions gives an empty list, not an error.
def test_no_collisions(sample_db):
    result = collisions.get_collisions(50000, 50000, radius_m=100)
    assert result.years == []


# A radius of 0, a negative one, or one above the limit is refused before any query.
@pytest.mark.parametrize("radius", [0, -5, collisions.MAX_RADIUS_M + 1])
def test_bad_radius(radius):
    result = collisions.get_collisions(1000, 1000, radius_m=radius)
    assert isinstance(result, ToolError)


# If the database fails, the tool returns a ToolError instead of crashing.
def test_database_failure(monkeypatch):
    def broken_connection():
        raise psycopg.OperationalError("database is down")

    monkeypatch.setattr(collisions, "get_connection", broken_connection)

    result = collisions.get_collisions(1000, 1000)
    assert isinstance(result, ToolError)
    assert "database is down" in result.error
