# The things we want to test.
import socket
import threading
import time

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


# OpenAI keeps the text of a call for a while. Reading it again costs a tenth, and storing it costs a quarter more.
def test_the_price_of_a_call():
    def price(read: int | None, stored: int | None) -> float:
        return llm.price_of({"input_tokens": 1_000_000, "output_tokens": 100_000, "input_token_details": {"cache_read": read, "cache_creation": stored}})

    assert price(None, None) == price(0, 0) == pytest.approx(0.10 + 0.05)
    assert price(1_000_000, 0) == pytest.approx(0.01 + 0.05)
    assert price(0, 1_000_000) == pytest.approx(0.125 + 0.05)
    assert price(800_000, 150_000) == pytest.approx(0.008 + 0.01875 + 0.005 + 0.05)
    # An answer that says nothing about its tokens.
    assert llm.price_of({}) == 0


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
        assert model.root_client.timeout.read == 0.2
        with pytest.raises(openai.APITimeoutError):
            model.invoke("hello")


# A service that keeps sending a tiny bit and never finishes. Each bit resets the client's own limit,
# so the whole call needs a limit too.
def test_dripping_service(monkeypatch):
    def drip(server):
        line, _ = server.accept()
        line.recv(65536)
        try:
            line.sendall(b"HTTP/1.1 200 OK\r\nContent-Length: 1000\r\n\r\n")
            for _ in range(40):
                time.sleep(0.05)
                line.sendall(b" ")
        except OSError:
            pass  # the client has gone

    with socket.create_server(("127.0.0.1", 0)) as server:
        threading.Thread(target=drip, args=(server,), daemon=True).start()
        monkeypatch.setenv("OPENAI_API_KEY", "test")
        monkeypatch.setenv("OPENAI_BASE_URL", f"http://127.0.0.1:{server.getsockname()[1]}")
        start = time.monotonic()
        with pytest.raises(openai.APITimeoutError):
            get_llm(max_retries=0, longest=0.3).invoke("hello")
        assert time.monotonic() - start < 1


# OpenAI has several addresses and the client waits at each one in turn, so waiting to connect must be short.
# Once it waited 30 seconds at each of four, and one call took two minutes.
def test_connecting_is_given_up_quickly(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test")
    assert 4 * get_llm().root_client.timeout.connect < llm.LONGEST_CALL_S


# An error or a stop inside the call must reach the caller as it is. The runner relies on this.
def test_errors_inside_a_call_come_out(monkeypatch):
    class Stop(httpx.BaseTransport):
        def handle_request(self, request):
            raise SystemExit("the credit is used up")

    monkeypatch.setenv("OPENAI_API_KEY", "test")
    with pytest.raises(SystemExit, match="credit"):
        get_llm(max_retries=0, http_client=httpx.Client(transport=Stop())).invoke("hello")
