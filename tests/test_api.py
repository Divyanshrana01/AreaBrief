# Tests for the web API, with a fake agent so nothing calls Groq.
import groq
import httpx
import pytest
from fastapi.testclient import TestClient

from areabrief import api
from areabrief.around import to_lon_lat
from areabrief.schemas import Briefing, ToolError

client = TestClient(api.app)


# Stands in for the compiled agent graph.
class FakeGraph:
    def __init__(self, error=None):
        self.error = error

    def invoke(self, state):
        if self.error:
            raise self.error
        briefing = Briefing(question=state["question"], postcodes=[], findings=[], summary="s", caveats=[])
        return {"briefing": briefing, "citations": []}


def use_fake(monkeypatch, error=None):
    monkeypatch.setattr(api, "get_llm", lambda **kwargs: None)
    monkeypatch.setattr(api, "build_graph", lambda llm, log: FakeGraph(error))


def test_page_and_health():
    assert "AI can make mistakes" in client.get("/").text
    assert client.get("/health").json() == {"status": "ok"}


def test_brief(monkeypatch):
    use_fake(monkeypatch)
    reply = client.post("/brief", json={"question": "CH1 2HU?"})
    assert reply.status_code == 200
    assert reply.json()["briefing"]["summary"] == "s"


# Empty or very long questions are rejected before the agent runs.
def test_bad_question():
    assert client.post("/brief", json={"question": ""}).status_code == 422
    assert client.post("/brief", json={"question": "a" * 501}).status_code == 422


# A used-up limit and a bad model reply become clear messages, not a crash.
def test_llm_errors(monkeypatch):
    response = httpx.Response(429, request=httpx.Request("POST", "https://example.test"))
    use_fake(monkeypatch, groq.RateLimitError("limit", response=response, body=None))
    assert client.post("/brief", json={"question": "CH1 2HU?"}).status_code == 429
    use_fake(monkeypatch, ValueError("malformed"))
    assert client.post("/brief", json={"question": "CH1 2HU?"}).status_code == 502


# The map gets its data, and an unknown postcode becomes a clear 404.
def test_around(monkeypatch):
    monkeypatch.setattr(api, "around", lambda postcode: {"postcode": postcode})
    assert client.get("/around", params={"postcode": "CH1 2HU"}).json() == {"postcode": "CH1 2HU"}
    monkeypatch.setattr(api, "around", lambda postcode: ToolError(error="not found"))
    assert client.get("/around", params={"postcode": "ZZ99 9ZZ"}).status_code == 404
    assert client.get("/around", params={"postcode": "X"}).status_code == 422


# Real postcode pairs from postcodes.io: start from one, step across the grid, and land on the other.
# 0.00002 degrees is about 2 m. Without the grid turn, the London pair would be 57 m out.
def test_to_lon_lat():
    assert to_lon_lat(51.507211, -0.128269, 1078, 1959) == pytest.approx([-0.112017, 51.524567], abs=2e-5)
    assert to_lon_lat(53.192445, -2.892096, -364, 1826) == pytest.approx([-2.897886, 53.208816], abs=2e-5)
