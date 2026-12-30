# Tests for the nearest bus stop and the nearest tram or underground stop, and for reading them from the government's file.
import os
import sys
from pathlib import Path

import psycopg
import pytest

from areabrief.fields import _label
from areabrief.schemas import ToolError
from areabrief.toollog import ToolLog
from areabrief.tools import TEAM_TOOLS, TOOLS, stops

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
import load_naptan

# A separate schema just for these tests, so the real table is never touched.
SCHEMA = "test_stops"
SAMPLE = [
    ("b1", "Bus Alpha", "bus", 1300, 1400),  # 500 m away (300-400-500 triangle)
    ("b2", "Bus Bravo", "bus", 1000, 1100),  # 100 m away
    ("b3", "Bus Far", "bus", 1000, 6100),  # 5100 m away, which is too far to count
    ("t1", "Tram Delta", "tram", 1000, 4000),  # 3000 m away
]


@pytest.fixture
def sample_db(monkeypatch):
    url = os.environ.get("DATABASE_URL")
    if not url:
        pytest.skip("needs Postgres: run with uv run --env-file .env pytest")
    with psycopg.connect(url, autocommit=True) as conn:
        conn.execute(f"DROP SCHEMA IF EXISTS {SCHEMA} CASCADE")
        conn.execute(f"CREATE SCHEMA {SCHEMA}")
        conn.execute(f"SET search_path TO {SCHEMA}")
        conn.execute(load_naptan.CREATE_STOPS)
        with conn.cursor() as cur:
            cur.executemany("INSERT INTO transport_stops VALUES (%s, %s, %s, %s, %s)", SAMPLE)
    monkeypatch.setattr(stops, "get_connection", lambda: psycopg.connect(url, options=f"-c search_path={SCHEMA}"))
    yield
    with psycopg.connect(url, autocommit=True) as conn:
        conn.execute(f"DROP SCHEMA IF EXISTS {SCHEMA} CASCADE")


# Each kind has its own list, the nearest first. A stop more than 5 km away is no help to anyone.
def test_nearest_stops(sample_db):
    def found(kind, *point):
        return [(one.name, one.distance_m) for one in stops.nearest_stops(*(point or (1000, 1000)), kind).stops]

    assert found("bus") == [("Bus Bravo", 100), ("Bus Alpha", 500)]
    assert found("tram") == [("Tram Delta", 3000)]
    assert found("tram", 90000, 90000) == []


def test_a_kind_we_do_not_have():
    assert "bus or tram" in stops.nearest_stops(1000, 1000, "ferry").error


# If the database fails, the tool returns a ToolError instead of crashing.
def test_database_failure(monkeypatch):
    def broken():
        raise psycopg.OperationalError("database is down")

    monkeypatch.setattr(stops, "get_connection", broken)
    result = stops.nearest_stops(1000, 1000, "bus")
    assert isinstance(result, ToolError) and "database is down" in result.error


# The question agent was tested without this look-up, so only the team has it.
def test_only_the_team_has_it():
    assert "nearest_stops" not in TOOLS and TEAM_TOOLS == TOOLS | {"nearest_stops": stops.nearest_stops}


# The label says what kind of stop it is, because its name alone could be a street.
def test_label():
    log = ToolLog({"nearest_stops": lambda **where: stops.StopsResult(kind="tram", stops=[
        stops.Stop(name="Cornbrook (Manchester Metrolink)", atco_code="t", distance_m=420)])})
    call = log.run("nearest_stops", {"easting": 1, "northing": 1, "kind": "tram"})
    assert _label(call, "stops.1.distance_m", log)[:2] == (
        "Straight-line distance from the point to Cornbrook (Manchester Metrolink), a tram or underground stop", "m")


# The file has every kind of stop. We keep marked bus stops, bus stations, and the trams and undergrounds of cities.
def test_reading_the_file(tmp_path, monkeypatch):
    rows = ["ATCOCode,CommonName,StopType,BusStopType,Easting,Northing,Status",
            "b1,High Street,BCT,MKD,1,2,active", "b2,Village,BCT,CUS,3,4,active", "b3,Bus Station,BCS,,5,6,active",
            "b4,Hail and ride,BCT,HAR,1,2,active", "b5,Old stop,BCT,MKD,1,2,inactive", "b6,No place,BCT,MKD,,,active",
            "9400ZZMACRN,Cornbrook (Manchester Metrolink),MET,,7,8,active", "9400ZZMACRN1,Cornbrook,PLT,,7,8,active",
            "9400ZZAVBTN,Bitton (Avon Valley Railway),MET,,9,9,active", "9100CHST,Chester Rail Station,RLY,,9,9,active"]
    path = tmp_path / "stops.csv"
    path.write_text("\n".join(rows))
    monkeypatch.setattr(load_naptan, "PATH", path)
    assert list(load_naptan.read_stops()) == [
        ("b1", "High Street", "bus", 1, 2), ("b2", "Village", "bus", 3, 4), ("b3", "Bus Station", "bus", 5, 6),
        ("9400ZZMACRN", "Cornbrook (Manchester Metrolink)", "tram", 7, 8)]
    assert load_naptan.read_stations() == [("9100CHST", "Chester Rail Station", 9, 9)]
