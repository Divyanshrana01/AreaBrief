# pytest loads this file automatically before every test file in this folder.
import os

import pytest

# Never send test runs to LangSmith, even when .env turns tracing on. This name wins over all the others.
os.environ["LANGSMITH_TRACING_V2"] = "false"


# Turn the Redis cache off for every test, so a real saved reply can never
# replace a test's fake reply. test_cache.py turns it back on where it needs it.
@pytest.fixture(autouse=True)
def no_cache(monkeypatch):
    monkeypatch.delenv("REDIS_URL", raising=False)
    monkeypatch.delenv("REPLAY_DIR", raising=False)
