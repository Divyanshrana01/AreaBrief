# atexit runs something when the program ends, os reads settings from the environment, psycopg talks to Postgres.
import atexit
import functools
import os
import threading
import time
from contextlib import AbstractContextManager

import psycopg
from psycopg_pool import ConnectionPool

from areabrief.http import silent_until

# Opening a connection takes longer than most of our questions, so a few stay open and visitors take turns.
# Our Postgres allows 100 in all.
MOST_CONNECTIONS = 20
# How long to wait for a free one. Without a database the first look-ups fail after this long.
WAIT_SECONDS = 5
# How long nobody asks a database that refused new connections. One search makes many look-ups, and each would wait for it.
REST_SECONDS = 10
# Held while a set of connections is made. Without it, the first visitors who come together would each make a set.
_making = threading.Lock()


# One set of open connections per database, made at the first question.
@functools.cache
def _pool(url: str) -> ConnectionPool:
    # Ask a connection if it still works before we use it. After a restart of the database none of them does, so when one is dead,
    # all the others are looked at and replaced at once. The pool would find them one by one, with a longer pause each time.
    def works(connection: psycopg.Connection) -> None:
        try:
            ConnectionPool.check_connection(connection)
        except psycopg.Error:
            pool.check()
            raise

    def gone(pool: ConnectionPool) -> None:
        silent_until[url] = time.monotonic() + REST_SECONDS

    pool = ConnectionPool(url, min_size=1, max_size=MOST_CONNECTIONS, timeout=WAIT_SECONDS, check=works, reconnect_timeout=WAIT_SECONDS / 2,
                          reconnect_failed=gone, open=True)
    atexit.register(pool.close)
    return pool


# Borrow a connection to our Postgres: "with get_connection() as conn". Changes are saved at the end, unless there was an error.
# DATABASE_URL holds everything: user, password, host, port and database name.
def get_connection() -> AbstractContextManager[psycopg.Connection]:
    # No default on purpose: if the setting is missing, fail loudly here,
    # instead of quietly connecting to the wrong database.
    url = os.environ["DATABASE_URL"]
    if time.monotonic() < silent_until.get(url, 0):
        raise psycopg.OperationalError("the database did not answer a moment ago")
    with _making:
        pool = _pool(url)
    return pool.connection()
