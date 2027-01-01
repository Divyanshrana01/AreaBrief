# httpx builds fake replies, pytest checks errors, and we test our own http file.
import gzip
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import httpx
import pytest

from areabrief import http


# Swap the real web call and the real waiting for fakes.
# "replies" is the list of things our web client gives back, in order:
# a number is a status code, an exception is a network failure.
# Returns the list of waits, so each test can check how long we "slept".
def fake_network(monkeypatch, replies):
    queue = list(replies)
    waits = []

    def fake_get(url, timeout):
        item = queue.pop(0)
        if isinstance(item, Exception):
            raise item
        return httpx.Response(item, json={"status": item}, request=httpx.Request("GET", url))

    monkeypatch.setattr(http.client, "get", fake_get)
    monkeypatch.setattr(http.time, "sleep", waits.append)
    return waits


# A good reply on the first try comes straight back, with no waiting.
def test_success_first_try(monkeypatch):
    waits = fake_network(monkeypatch, [200])
    assert http.get_json("https://example.test") == {"status": 200}
    assert waits == []


# A 404 will never fix itself, so we fail at once and do not retry.
def test_404_fails_without_retry(monkeypatch):
    waits = fake_network(monkeypatch, [404])
    with pytest.raises(httpx.HTTPStatusError):
        http.get_json("https://example.test")
    assert waits == []


# Short failures (429, then 503) are retried, waiting 1s then 2s, then it works.
def test_retries_then_succeeds(monkeypatch):
    waits = fake_network(monkeypatch, [429, 503, 200])
    assert http.get_json("https://example.test") == {"status": 200}
    assert waits == [1, 2]


# A timeout counts as a short failure too, so it is retried.
def test_timeout_is_retried(monkeypatch):
    waits = fake_network(monkeypatch, [httpx.ReadTimeout("slow"), 200])
    assert http.get_json("https://example.test") == {"status": 200}
    assert waits == [1]


# If every try fails, we give up after 4 tries with waits of 1s, 2s and 4s.
def test_gives_up_after_all_retries(monkeypatch):
    waits = fake_network(monkeypatch, [503, 503, 503, 503])
    with pytest.raises(RuntimeError, match="gave up after 4 tries"):
        http.get_json("https://example.test")
    assert waits == [1, 2, 4]


# A service that gave no answer at all is left alone for a while. One search makes many look-ups, and each of them would
# wait just as long for nothing.
def test_a_silent_service_is_left_alone(monkeypatch):
    now = [100.0]
    monkeypatch.setattr(http.time, "monotonic", lambda: now[0])
    waits = fake_network(monkeypatch, [httpx.ConnectError("no internet")] * 4 + [200, 200])
    with pytest.raises(RuntimeError, match="gave up after 4 tries"):
        http.get_json("https://example.test/a")
    with pytest.raises(RuntimeError, match="example.test did not answer a moment ago"):
        http.get_json("https://example.test/b")
    assert waits == [1, 2, 4]
    # Other services are asked as usual, and this one gets a new chance later.
    assert http.get_json("https://other.test") == {"status": 200}
    now[0] += http.REST_SECONDS
    assert http.get_json("https://example.test/b") == {"status": 200}


# A bad answer to one address says nothing about the others: the police answer 503 when an area has too many crimes.
def test_a_bad_answer_is_not_silence(monkeypatch):
    fake_network(monkeypatch, [503, 503, 503, 503, 200])
    with pytest.raises(RuntimeError, match="gave up"):
        http.get_json("https://example.test/a")
    assert http.get_json("https://example.test/b") == {"status": 200}


# One search makes about a hundred small look-ups. They share an open connection, because opening a new one takes most of the time.
def test_look_ups_share_a_connection():
    opened = []

    class Service(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"  # the kind that can stay open

        def setup(self):
            opened.append(self.client_address)
            super().setup()

        def do_GET(self):
            self.send_response(200)
            self.send_header("Content-Length", "2")
            self.end_headers()
            self.wfile.write(b"{}")

        def log_message(self, *words):
            pass

    with ThreadingHTTPServer(("127.0.0.1", 0), Service) as service:
        threading.Thread(target=service.serve_forever, daemon=True).start()
        for name in "abc":
            assert http.get_json(f"http://127.0.0.1:{service.server_port}/{name}") == {}
        service.shutdown()
    assert len(opened) == 1


# A web page is asked for only once, because a search opens many pages and can do without one of them. A site that gives no
# answer is left alone for a while, like every service. Redirects are followed, because sites move their pages.
def test_a_page_is_asked_for_once(monkeypatch):
    asked, replies = [], [httpx.Response(200, text="<p>Hello</p>"), httpx.Response(503), httpx.ReadTimeout("slow")]

    def fake_get(url, **settings):
        asked.append((url, settings["follow_redirects"], settings["timeout"]))
        reply = replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        reply.request = httpx.Request("GET", url)
        return reply

    monkeypatch.setattr(http.httpx, "get", fake_get)
    assert http.get_page("https://example.test/a") == "<p>Hello</p>" and asked == [("https://example.test/a", True, http.TIMEOUT_SECONDS)]
    with pytest.raises(RuntimeError, match="status 503"):
        http.get_page("https://example.test/b")
    with pytest.raises(RuntimeError, match="network error"):
        http.get_page("https://example.test/c")
    with pytest.raises(RuntimeError, match="did not answer a moment ago"):
        http.get_page("https://example.test/d")
    assert len(asked) == 3
    # In replay mode nothing touches the network.
    monkeypatch.setenv("REPLAY_DIR", "nowhere")
    with pytest.raises(RuntimeError, match="no recorded reply"):
        http.get_page("https://other.test/")


# Replay mode reads the saved file and never touches the network.
def test_replay_reads_saved_reply(monkeypatch, tmp_path):
    fake_network(monkeypatch, [])
    monkeypatch.setenv("REPLAY_DIR", str(tmp_path))
    saved = {"status": 200, "body": {"ok": True}}
    path = http.fixture_path("https://example.test/CH1%202HU", str(tmp_path))
    path.write_bytes(gzip.compress(json.dumps(saved).encode()))
    assert http.get_json("https://example.test/ch12hu") == {"ok": True}


# A recorded error, or a URL that was never recorded, fails loudly.
def test_replay_errors(monkeypatch, tmp_path):
    fake_network(monkeypatch, [])
    monkeypatch.setenv("REPLAY_DIR", str(tmp_path))
    with pytest.raises(RuntimeError, match="no recorded reply"):
        http.get_json("https://example.test/missing")
    path = http.fixture_path("https://example.test/bad", str(tmp_path))
    path.write_bytes(gzip.compress(b'{"status": 404, "body": null}'))
    with pytest.raises(RuntimeError, match="status 404"):
        http.get_json("https://example.test/bad")
