# httpx builds fake replies, pytest checks errors, and we test our own http file.
import gzip
import json

import httpx
import pytest

from areabrief import http


# Swap the real web call and the real waiting for fakes.
# "replies" is the list of things httpx.get gives back, in order:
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

    monkeypatch.setattr(http.httpx, "get", fake_get)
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
