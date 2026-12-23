# os reads REDIS_URL, logging lets us check the hit message, uuid makes unique keys.
import logging
import os
import uuid

import pytest
import redis

from areabrief import cache

# Read REDIS_URL now, before conftest.py turns the cache off for each test.
REDIS_URL = os.environ.get("REDIS_URL")


# A fetch function that counts how many times it really ran.
def counting_fetch(calls: list):
    def fetch():
        calls.append(1)
        return {"answer": 42}

    return fetch


# With no REDIS_URL, the cache is off: every call runs fetch().
def test_cache_off_without_url():
    calls: list = []
    fetch = counting_fetch(calls)
    assert cache.get_or_fetch("any-key", 60, fetch) == {"answer": 42}
    assert cache.get_or_fetch("any-key", 60, fetch) == {"answer": 42}
    assert len(calls) == 2


# With real Redis: the second identical call comes from the cache, and says so in the log.
def test_second_call_is_cached(monkeypatch, caplog):
    if not REDIS_URL:
        pytest.skip("needs Redis: run with uv run --env-file .env pytest")
    monkeypatch.setenv("REDIS_URL", REDIS_URL)
    key = f"test:{uuid.uuid4()}"  # unique, so old runs cannot interfere
    calls: list = []
    fetch = counting_fetch(calls)

    try:
        with caplog.at_level(logging.INFO, logger="areabrief.cache"):
            first = cache.get_or_fetch(key, 60, fetch)
            second = cache.get_or_fetch(key, 60, fetch)
        assert first == second == {"answer": 42}
        assert len(calls) == 1
        assert f"cache hit: {key}" in caplog.text
    finally:
        # Remove the test key, so nothing is left behind.
        redis.Redis.from_url(REDIS_URL).delete(key)


# If Redis is down, the cache steps aside and fetch() still runs. No crash.
def test_redis_down_falls_back(monkeypatch):
    monkeypatch.setenv("REDIS_URL", "redis://localhost:1/0")  # nothing listens on port 1
    calls: list = []
    assert cache.get_or_fetch("any-key", 60, counting_fetch(calls)) == {"answer": 42}
    assert len(calls) == 1
