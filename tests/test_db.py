# Tests for the shared database connections. They need our local database, and skip without DATABASE_URL.
import os
import time
from concurrent.futures import ThreadPoolExecutor

import psycopg
import pytest

from areabrief import db

NEEDS_DB = pytest.mark.skipif("DATABASE_URL" not in os.environ, reason="needs the local database")


# Opening a connection takes longer than most of our questions, and our Postgres allows only 100.
# So 200 look-ups share a few, and wait for their turn.
@NEEDS_DB
def test_many_visitors_share_a_few_connections():
    def look_up(_):
        with db.get_connection() as conn:
            conn.execute("SELECT pg_sleep(0.01)")
            return conn.execute("SELECT pg_backend_pid()").fetchone()[0]

    with ThreadPoolExecutor(60) as pool:
        assert len(set(pool.map(look_up, range(200)))) <= db.MOST_CONNECTIONS


# If the database ends a connection, for example when it starts again, the next visitor must not get the broken one.
@NEEDS_DB
def test_a_broken_connection_is_replaced():
    with db.get_connection() as conn:
        number = conn.execute("SELECT pg_backend_pid()").fetchone()[0]
    with psycopg.connect(os.environ["DATABASE_URL"], autocommit=True) as other:
        other.execute("SELECT pg_terminate_backend(%s)", [number])
    with db.get_connection() as conn:
        assert conn.execute("SELECT 1").fetchone()[0] == 1


# After a restart of the database, every open connection is dead. Found one by one, they cost the next visitor so much time that the
# question failed.
@NEEDS_DB
def test_all_connections_are_replaced_after_a_restart(monkeypatch):
    url = os.environ["DATABASE_URL"]
    monkeypatch.setenv("DATABASE_URL", url + ("&" if "?" in url else "?") + "application_name=areabrief_restart_test")

    def look_up(seconds):
        with db.get_connection() as conn:
            return conn.execute("SELECT pg_sleep(%s)", [seconds]).fetchone()

    with ThreadPoolExecutor(10) as pool:
        list(pool.map(look_up, [0.5] * 10))
    with psycopg.connect(url, autocommit=True) as other:
        [ended] = other.execute("SELECT count(pg_terminate_backend(pid)) FROM pg_stat_activity WHERE application_name = 'areabrief_restart_test'").fetchone()
    assert ended > 5
    start = time.monotonic()
    look_up(0)
    assert time.monotonic() - start < 3


# Without a database, only the first visitors wait for it. For a while after that everyone hears it at once, and then it gets a
# new chance.
def test_a_dead_database_is_left_alone_for_a_while(monkeypatch):
    monkeypatch.setenv("DATABASE_URL", "postgresql://nobody:secret@127.0.0.1:1/rest")
    monkeypatch.setattr(db, "WAIT_SECONDS", 1)
    monkeypatch.setattr(db, "REST_SECONDS", 1)

    def waited() -> float:
        start = time.monotonic()
        with pytest.raises(psycopg.Error) as error, db.get_connection():
            pass
        assert "secret" not in str(error.value)
        return time.monotonic() - start

    assert waited() > 0.9 and waited() < 0.1 and waited() < 0.1
    time.sleep(1)
    assert waited() > 0.5


# When all connections are busy, the next visitor waits too. That says nothing about the database, so it is not left alone.
@NEEDS_DB
def test_a_busy_database_is_not_dead(monkeypatch):
    url = os.environ["DATABASE_URL"]
    monkeypatch.setenv("DATABASE_URL", url + ("&" if "?" in url else "?") + "application_name=areabrief_busy_test")
    monkeypatch.setattr(db, "WAIT_SECONDS", 0.5)
    monkeypatch.setattr(db, "MOST_CONNECTIONS", 1)
    with db.get_connection(), pytest.raises(psycopg.Error), db.get_connection():
        pass
    with db.get_connection() as conn:
        assert conn.execute("SELECT 1").fetchone()[0] == 1


# Without a database a look-up fails soon and as a database error, which every look-up already turns into words.
def test_no_database_fails_soon(monkeypatch):
    monkeypatch.setenv("DATABASE_URL", "postgresql://nobody:x@127.0.0.1:1/none")
    start = time.monotonic()
    with pytest.raises(psycopg.Error), db.get_connection() as conn:
        conn.execute("SELECT 1")
    assert time.monotonic() - start < db.WAIT_SECONDS + 2
