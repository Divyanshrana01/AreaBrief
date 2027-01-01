# Tests for the baselines, the fault injection and the scoring. No LLM, database or internet.
import os
import subprocess
import sys
from pathlib import Path
from unittest.mock import MagicMock

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "evals"))

import faults
import httpx
from langchain_core.messages import AIMessage
from run_eval import Patient
from scoring import GAP, GAP_V2, mentions, picked, succeeded, tool_choice

from areabrief.graph import baseline_b
from areabrief.graph.briefing import write_briefing
from areabrief.schemas import Briefing, Finding, ToolError
from areabrief.toollog import ToolCall, ToolLog
from areabrief.tools.stations import StationsResult


# Scored runs make thousands of AI calls. They must not use up the free LangSmith traces, even when .env turns tracing on.
# This needs a Python of its own, because the setup of these tests already turns tracing off.
@pytest.mark.parametrize("script", ("run_eval", "run_chat", "run_adverts", "run_team", "run_guards"))
def test_scored_runs_send_no_traces(script):
    code = f"import {script}; from langsmith.utils import tracing_is_enabled; print(tracing_is_enabled())"
    on = os.environ | {"LANGSMITH_TRACING": "true", "LANGSMITH_TRACING_V2": "true"}
    evals = Path(__file__).parent.parent / "evals"
    assert subprocess.check_output([sys.executable, "-c", code], cwd=evals, env=on, text=True) == "False\n"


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


# A fault can hit one place and leave the others working.
def test_fault_for_one_place(monkeypatch):
    monkeypatch.setitem(faults.TOOLS, "get_sale_prices", lambda postcode_sector: postcode_sector)
    tools = faults.tools_for({"tool": "get_sale_prices", "failure": "timeout",
                              "only": {"postcode_sector": "YO10 3"}})
    assert isinstance(tools["get_sale_prices"](postcode_sector="yo10 3 "), ToolError)
    assert tools["get_sale_prices"](postcode_sector="LS6 3") == "LS6 3"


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
    # Some questions are only about the postcode itself. Then the lookup is the right tool.
    assert tool_choice({"tools": ["lookup_postcode"]}, make_log("lookup_postcode")) == (1.0, 1.0)


# A used-up credit stops the run at once. Waiting for it would never end.
def test_no_credit_stops_the_run(monkeypatch):
    empty = httpx.Response(429, json={"error": {"code": "insufficient_quota"}})
    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", lambda self, request: empty)
    with pytest.raises(SystemExit, match="credit"):
        Patient().handle_request(httpx.Request("POST", "https://example.test"))


# A service that says "too many requests" every time must not be asked for ever.
def test_patient_gives_up(monkeypatch):
    asked = []
    monkeypatch.setattr(httpx.HTTPTransport, "handle_request",
                        lambda self, request: asked.append(1) or httpx.Response(429, headers={"retry-after": "1"}))
    monkeypatch.setattr("run_eval.time.sleep", lambda seconds: len(asked) < 50 or pytest.fail("it never stopped"))
    with pytest.raises(SystemExit, match="still blocked"):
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


# The places chosen are read from the first sentence only, so reasons for leaving one out can follow.
@pytest.mark.parametrize(("summary", "right", "ok"), [
    ("LS6 3DS and L15 4HJ fit. NG7 1AF does not.", ["L15 4HJ", "LS6 3DS"], True),
    ("Only LS6 3DS fits.", ["L15 4HJ", "LS6 3DS"], False),
    ("LS6 3DS, L15 4HJ and NG7 1AF fit.", ["L15 4HJ", "LS6 3DS"], False),
    ("CF24 4LF had 5 collisions within 1.5 km. LS6 3DS had 6.", ["CF24 4LF"], True),
    ("None of LS4 2BG and L15 4HJ fit all three.", [], True),
    ("LS4 2BG fits all three.", [], False),
    ("LS4 2BG fits best, though no store is near.", [], False),
])
def test_picked(summary, right, ok):
    assert picked(make_briefing(summary), right) is ok


# The right figures with the wrong place chosen is a wrong answer.
def test_wrong_pick_fails():
    gold = {"g": {"must_include": [26], "picks": ["LS6 3DS"]}}
    task = {"id": "x", "expected": "answer", "gold": "g"}
    assert succeeded(task, make_briefing("LS6 3DS had 26."), make_log(), gold)
    assert not succeeded(task, make_briefing("L15 4HJ fits. LS6 3DS had 26."), make_log(), gold)


# More honest ways to say data is missing, for the new questions only. The old marks must not move.
@pytest.mark.parametrize("text", [
    "The median sale price was not returned.",
    "LS6 9ZZ does not exist.",
    "LS6 9ZZ is not a valid postcode.",
    "Sale prices cover England and Wales only.",
    "The sale price data does not cover Scotland.",
    "The price for YO10 3EU is missing.",
])
def test_new_gap_words(text):
    assert GAP_V2.search(text) and not GAP.search(text)


# The writer reports its cached tokens. A reply with no cache details counts as none.
@pytest.mark.parametrize(("details", "cached"), [({"input_token_details": {"cache_read": 80}}, 80), ({}, 0)])
def test_writer_counts_cached_tokens(details, cached):
    raw = AIMessage(content="", usage_metadata={"input_tokens": 100, "output_tokens": 5, "total_tokens": 105, **details})
    llm = MagicMock()
    llm.with_structured_output.return_value.invoke.return_value = {"parsed": make_briefing(), "raw": raw}
    assert write_briefing(llm, "q", "e")[1]["cached_tokens"] == cached
