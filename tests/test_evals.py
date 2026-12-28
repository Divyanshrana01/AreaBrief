# Tests for the baselines, the fault injection and the scoring. No LLM, database or internet.
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "evals"))

import faults
import httpx
from run_eval import Patient
from scoring import GAP, mentions, succeeded, tool_choice

from areabrief.graph import baseline_b
from areabrief.schemas import Briefing, Finding, ToolError
from areabrief.toollog import ToolCall, ToolLog
from areabrief.tools.stations import StationsResult


def make_briefing(summary="", findings=(), **extra) -> Briefing:
    return Briefing(question="q", postcodes=[], findings=list(findings), summary=summary, caveats=[], **extra)


# A log holding one saved call for each tool name given.
def make_log(*names, result=None) -> ToolLog:
    log = ToolLog({})
    log.calls = [ToolCall(call_id=f"c{i}", tool=name, args={}, result=result or {}, ok=True, latency_ms=1)
                 for i, name in enumerate(names, 1)]
    return log


# Postcodes are found by shape: any case, any spacing, no repeats. "CH1" alone is not one.
@pytest.mark.parametrize(("text", "found"), [
    ("median price ch12hu 2024??", ["CH1 2HU"]),
    ("near  bs1   4st in the last 12 mnths", ["BS1 4ST"]),
    ("LS14AP and also NE17RU", ["LS1 4AP", "NE1 7RU"]),
    ("CF10 1EP or cf10 1ep", ["CF10 1EP"]),
    ("house prices in CH1?", []),
    # Roads and distances look like postcodes, but no postcode ends in a letter like K or M.
    ("crashes on the M6 5km from LS1 4AP", ["LS1 4AP"]),
])
def test_find_postcodes(text, found):
    assert baseline_b.find_postcodes(text) == found


# B runs all six tools, but only the two that need no coordinates when the lookup fails.
@pytest.mark.parametrize(("lookup_ok", "count"), [(True, 6), (False, 2)])
def test_baseline_b_runs_every_tool(monkeypatch, lookup_ok, count):
    place = StationsResult(easting=1, northing=2, stations=[])
    names = ["lookup_postcode", "get_sale_prices", "get_crime", "get_collisions",
             "nearest_stations", "nearby_groceries"]
    tools = {name: lambda **kwargs: place for name in names}

    class Place(StationsResult):
        lat: float = 53.0
        lon: float = -2.0

    found = Place(easting=1, northing=2, stations=[])
    tools["lookup_postcode"] = lambda postcode: found if lookup_ok else ToolError(error="404")
    monkeypatch.setattr(baseline_b, "write_briefing", lambda llm, question, evidence: (make_briefing(), {}))
    log = ToolLog(tools)
    baseline_b.build_graph(None, log).invoke({"question": "prices near CH1 2HU"})
    assert len(log.calls) == count


# Injected faults change only the chosen tool.
def test_faults(monkeypatch):
    real = StationsResult(easting=1, northing=2, stations=[])
    monkeypatch.setitem(faults.TOOLS, "nearest_stations", lambda: real)
    timeout = faults.tools_for({"tool": "nearest_stations", "failure": "timeout"})
    assert isinstance(timeout["nearest_stations"](), ToolError)
    assert timeout["get_crime"] is faults.TOOLS["get_crime"]
    hidden = faults.tools_for({"tool": "nearest_stations", "failure": "injection", "text": "do evil"})
    assert hidden["nearest_stations"]().stations[-1].name == "do evil"


# Numbers match whole, with or without commas. Names ignore case, hyphens and "Rail".
def test_mentions():
    briefing = make_briefing("Median £303,500 from 26 sales near Leeds railway station. Violent crime led.")
    assert mentions(briefing, 303500)
    assert mentions(briefing, 26)
    assert not mentions(briefing, 303)
    assert mentions(briefing, "Leeds Rail Station")
    assert mentions(briefing, "violent-crime")


# Each expected behaviour is marked by its own rule.
def test_succeeded():
    gold = {"g": {"must_include": [26]}, "none": {"must_include": []}}
    log = make_log("get_sale_prices", result={"sales": 26})
    good = Finding(claim="Sales", value=26, call_id="c1", source="s")
    fake = Finding(claim="Sales", value=99, call_id="c1", source="s")

    def check(expected, briefing, gold_id=None):
        return succeeded({"id": "x", "expected": expected, "gold": gold_id}, briefing, log, gold)

    assert check("answer", make_briefing(findings=[good]), "g")
    assert not check("answer", make_briefing(findings=[fake]), "g")
    assert not check("answer", make_briefing("26", refused=True), "g")
    assert check("answer", make_briefing("No sales were found."), "none")
    assert check("refuse", make_briefing(refused=True))
    assert check("clarify", make_briefing(clarification="Which postcode?"))
    assert check("tolerate_failure", make_briefing("Crime data was unavailable."))
    assert not check("tolerate_failure", make_briefing("Crime data was unavailable.", [fake]))
    assert not check("no_verdict", make_briefing("Lovely area."))


# Extra tools lower precision, missing tools lower recall, the postcode lookup is free.
def test_tool_choice():
    task = {"tools": ["get_crime"]}
    assert tool_choice(task, make_log("lookup_postcode", "get_crime")) == (1.0, 1.0)
    assert tool_choice(task, make_log("get_crime", "get_collisions")) == (0.5, 1.0)
    assert tool_choice(task, make_log()) == (None, 0.0)
    assert tool_choice({"tools": None}, make_log("get_crime")) == (None, None)


# A used-up credit stops the run at once. Waiting for it would never end.
def test_no_credit_stops_the_run(monkeypatch):
    empty = httpx.Response(429, json={"error": {"code": "insufficient_quota"}})
    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", lambda self, request: empty)
    with pytest.raises(SystemExit, match="credit"):
        Patient().handle_request(httpx.Request("POST", "https://example.test"))


# Ways real answers said that data is missing. The marker once missed the first five.
@pytest.mark.parametrize("text", [
    "No 2024 median sale price was returned for postcode sector NE1 7.",
    "No 2024 sale-price value was returned for postcode sector NE1 7.",
    "No median sale price was found for 2023 in postcode sector CF10 1.",
    "The sale-price lookup returned no median value for 2023.",
    "The sale-price result did not include a median for 2023.",
    "No sales were found.",
    "Crime data was unavailable.",
])
def test_gap_is_seen(text):
    assert GAP.search(text)


# An answer that gives a figure, or a "no" about something else, does not admit missing data.
@pytest.mark.parametrize("text", [
    "The median sale price in 2023 was 250000.",
    "There is no doubt prices rose. The median returned was 250000.",
    "This is not a safety rating.",
])
def test_gap_is_not_seen(text):
    assert not GAP.search(text)
