# The things we want to test.
import socket

import httpx
import openai
import pytest

from areabrief import llm
from areabrief.llm import MODEL, get_llm


# Checks that get_llm() picks the model we chose. It never calls OpenAI.
def test_get_llm_uses_pinned_model(monkeypatch):
    # Set a fake key just for this test, so no real key is needed.
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    assert get_llm().model_name == MODEL


# An AI service that takes the question and then never replies. We must give up, not wait for ever.
# This happened once in a test run: one lost reply held it for over an hour.
# The runner brings its own web client, so the limit must hold for that one too.
@pytest.mark.parametrize("client", [None, httpx.Client()])
def test_silent_service(monkeypatch, client):
    with socket.create_server(("127.0.0.1", 0)) as silent:
        monkeypatch.setenv("OPENAI_API_KEY", "test")
        monkeypatch.setenv("OPENAI_BASE_URL", f"http://127.0.0.1:{silent.getsockname()[1]}")
        monkeypatch.setattr(llm, "TIMEOUT_SECONDS", 0.2, raising=False)
        model = get_llm(max_retries=0, http_client=client)
        # Checked before calling, so this test can fail but never hang.
        assert model.root_client.timeout == 0.2
        with pytest.raises(openai.APITimeoutError):
            model.invoke("hello")
