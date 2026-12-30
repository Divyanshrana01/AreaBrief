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


# Without a database a look-up fails soon and as a database error, which every look-up already turns into words.
def test_no_database_fails_soon(monkeypatch):
    monkeypatch.setenv("DATABASE_URL", "postgresql://nobody:x@127.0.0.1:1/none")
    start = time.monotonic()
    with pytest.raises(psycopg.Error), db.get_connection() as conn:
        conn.execute("SELECT 1")
    assert time.monotonic() - start < db.WAIT_SECONDS + 2
