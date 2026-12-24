# pytest loads this file automatically before every test file in this folder.
import pytest


# Turn the Redis cache off for every test, so a real saved reply can never
# replace a test's fake reply. test_cache.py turns it back on where it needs it.
@pytest.fixture(autouse=True)
def no_cache(monkeypatch):
    monkeypatch.delenv("REDIS_URL", raising=False)
    monkeypatch.delenv("REPLAY_DIR", raising=False)
