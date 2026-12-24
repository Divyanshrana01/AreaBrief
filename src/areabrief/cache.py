# json stores replies as text, logging records hits, os reads REDIS_URL, redis talks to Redis.
import functools
import json
import logging
import os
from collections.abc import Callable
from typing import Any

import redis

# A logger named after this file, so cache messages show where they came from.
logger = logging.getLogger(__name__)


# One Redis client per URL, made once and reused.
@functools.cache
def _client(url: str) -> redis.Redis:
    return redis.Redis.from_url(url)


# Return a saved reply if we have one, otherwise call fetch() and save its result.
# key: a name for this reply, like "crime:53.192445:-2.892096:2026-10".
# ttl_seconds: how long the saved copy stays before it is fetched again.
# With no REDIS_URL, or in replay mode (REPLAY_DIR), the cache is off and fetch() always runs.
def get_or_fetch(key: str, ttl_seconds: int, fetch: Callable[[], Any]) -> Any:
    url = os.environ.get("REDIS_URL")
    if not url or os.environ.get("REPLAY_DIR"):
        return fetch()

    # Try the cache first. If Redis is down, carry on without it:
    # the cache only makes things faster, it must never make a tool fail.
    try:
        saved = _client(url).get(key)
        if saved is not None:
            logger.info("cache hit: %s", key)
            return json.loads(saved)
    except redis.RedisError as error:
        logger.warning("cache unavailable, fetching directly: %s", error)
        return fetch()

    # Not saved yet: fetch it, then save a copy for next time.
    logger.info("cache miss: %s", key)
    value = fetch()
    try:
        _client(url).set(key, json.dumps(value), ex=ttl_seconds)
    except redis.RedisError as error:
        logger.warning("could not save to cache: %s", error)
    return value
