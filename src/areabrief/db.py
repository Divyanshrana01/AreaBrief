# atexit runs something when the program ends, os reads settings from the environment, psycopg talks to Postgres.
import atexit
import functools
import os
import threading
from contextlib import AbstractContextManager

import psycopg
from psycopg_pool import ConnectionPool

# Opening a connection takes longer than most of our questions, so a few stay open and visitors take turns.
# Our Postgres allows 100 in all.
MOST_CONNECTIONS = 20
# How long to wait for a free one. Without a database every look-up fails after this long.
WAIT_SECONDS = 5
# Held while a set of connections is made. Without it, the first visitors who come together would each make a set.
_making = threading.Lock()


# One set of open connections per database, made at the first question.
@functools.cache
def _pool(url: str) -> ConnectionPool:
    # "check" asks a connection if it still works before we use it, because the database can have started again since.
    pool = ConnectionPool(url, min_size=1, max_size=MOST_CONNECTIONS, timeout=WAIT_SECONDS, check=ConnectionPool.check_connection, open=True)
    atexit.register(pool.close)
    return pool


# Borrow a connection to our Postgres: "with get_connection() as conn". Changes are saved at the end, unless there was an error.
# DATABASE_URL holds everything: user, password, host, port and database name.
def get_connection() -> AbstractContextManager[psycopg.Connection]:
    # No default on purpose: if the setting is missing, fail loudly here,
    # instead of quietly connecting to the wrong database.
    url = os.environ["DATABASE_URL"]
    with _making:
        pool = _pool(url)
    return pool.connection()
