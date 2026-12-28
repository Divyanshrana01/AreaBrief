# Tests for the fixed script with the agent's figure check. No LLM, database or internet.
import pytest
from pydantic import BaseModel

from areabrief.graph import agent, baseline_b_checked
from areabrief.schemas import FieldBriefing, FieldFinding
from areabrief.toollog import ToolLog

NAMES = ["lookup_postcode", "get_sale_prices", "get_crime", "get_collisions", "nearest_stations", "nearby_groceries"]


class Place(BaseModel):
    postcode: str = "CH1 2HU"
    easting: int = 340000
    northing: int = 366000
    lat: float = 53.0
    lon: float = -2.0


# Run the script with prepared answers. Returns the final state, the log, and the evidence shown each time.
def run_with(monkeypatch, *values, question="Where is CH1 2HU?"):
    waiting, shown = list(values), []

    def writer(llm, question, evidence, **settings):
        shown.append(evidence)
        finding = FieldFinding(claim="Easting", value=waiting.pop(0), call_id="c1", source="s", field="easting")
        briefing = FieldBriefing(question=question, postcodes=[], findings=[finding], summary="Here.", caveats=[])
        return briefing, {"llm_calls": 1, "input_tokens": 10, "output_tokens": 5}

    monkeypatch.setattr(agent, "write_briefing", writer)
    log = ToolLog({name: lambda **settings: Place() for name in NAMES})
    return baseline_b_checked.build_graph(None, log).invoke({"question": question}), log, shown


# It still runs every tool once, and a right figure needs only one LLM call.
def test_right_figure_passes(monkeypatch):
    state, log, _ = run_with(monkeypatch, 340000)
    assert [call.tool for call in log.calls] == NAMES
    assert state["briefing"].findings[0].value == 340000
    assert state["usage"]["llm_calls"] == 1


# A wrong figure gets one more try, and is blocked if it is still wrong. This is the agent's rule.
@pytest.mark.parametrize(("values", "blocked"), [((999, 340000), False), ((999, 999), True)])
def test_wrong_figure_is_retried_then_blocked(monkeypatch, values, blocked):
    state, _, shown = run_with(monkeypatch, *values)
    assert len(shown) == 2 and "not 999" in shown[1]
    assert state.get("blocked", False) is blocked
    assert "999" not in state["briefing"].model_dump_json()
