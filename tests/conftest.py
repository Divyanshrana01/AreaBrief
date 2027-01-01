# pytest loads this file automatically before every test file in this folder.
import os
import sys
import threading
import time

import psycopg
import pytest
import uvicorn

from areabrief import http

# Never send test runs to LangSmith, even when .env turns tracing on. This name wins over all the others.
os.environ["LANGSMITH_TRACING_V2"] = "false"


# Turn the Redis cache off for every test, so a real saved reply can never
# replace a test's fake reply. test_cache.py turns it back on where it needs it.
@pytest.fixture(autouse=True)
def no_cache(monkeypatch):
    monkeypatch.delenv("REDIS_URL", raising=False)
    monkeypatch.delenv("REPLAY_DIR", raising=False)


# A service that did not answer in one test must not be left alone in the next one.
@pytest.fixture(autouse=True)
def every_service_answers():
    http.silent_until.clear()


# A test must never open the real websites of the letting agents. One that needs such a page brings its own.
@pytest.fixture(autouse=True)
def agents_are_closed(monkeypatch):
    def closed(url):
        raise RuntimeError(f"a test tried to open {url}")

    if lettings := sys.modules.get("areabrief.lettings"):  # most tests do not need that part, so it is not loaded for them
        monkeypatch.setattr(lettings, "get_page", closed)


# For tests that need our own records. A database without them is not enough, so on GitHub these tests are left out.
@pytest.fixture
def our_data():
    if "DATABASE_URL" not in os.environ:
        pytest.skip("needs Postgres: run with uv run --env-file .env pytest")
    with psycopg.connect(os.environ["DATABASE_URL"]) as conn:
        if conn.execute("SELECT to_regclass('street_numbers')").fetchone()[0] is None:
            pytest.skip("needs our records: run the load scripts first")


# Our real server, on a free port.
@pytest.fixture(scope="module")
def site():
    from areabrief import (
        api,  # here, so that a test of one small part does not load the whole website
    )

    server = uvicorn.Server(uvicorn.Config(api.app, port=0, log_level="warning"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    while not server.started:
        time.sleep(0.02)
    yield f"http://127.0.0.1:{server.servers[0].sockets[0].getsockname()[1]}"
    server.should_exit = True
    thread.join()
