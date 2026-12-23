# os reads settings from the environment, psycopg talks to Postgres.
import os

import psycopg


# Open a connection to our Postgres.
# DATABASE_URL holds everything: user, password, host, port and database name,
def get_connection() -> psycopg.Connection:
    # No default on purpose: if the setting is missing, fail loudly here,
    # instead of quietly connecting to the wrong database.
    url = os.environ["DATABASE_URL"]
    return psycopg.connect(url)
