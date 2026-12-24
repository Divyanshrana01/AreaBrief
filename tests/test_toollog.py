# Tests for the tool log, using fake tools so no database or internet is needed.
from pydantic import BaseModel

from areabrief.schemas import ToolError
from areabrief.toollog import ToolLog
from areabrief.tools import TOOLS


# A tiny result shape for the fake tool.
class FakeResult(BaseModel):
    total: int


# A fake tool that always works.
def fake_count(radius_m: int) -> FakeResult:
    return FakeResult(total=radius_m * 2)


# A fake tool that always fails the way real tools do.
def fake_broken() -> ToolError:
    return ToolError(error="database is down")


FAKE_TOOLS = {"fake_count": fake_count, "fake_broken": fake_broken}


# The registry should hold all six tools under their own names.
def test_registry_has_all_tools():
    assert set(TOOLS) == {
        "lookup_postcode",
        "get_crime",
        "get_sale_prices",
        "get_collisions",
        "nearest_stations",
        "nearby_groceries",
    }


# A working call is saved with its id, args and result.
def test_call_is_saved():
    log = ToolLog(FAKE_TOOLS)
    call = log.run("fake_count", {"radius_m": 500})
    assert call.call_id == "c1"
    assert call.ok is True
    assert call.result == {"total": 1000}
    assert call.latency_ms >= 0
    assert log.get("c1") == call


# Ids go up by one for each call, in order.
def test_ids_go_up():
    log = ToolLog(FAKE_TOOLS)
    log.run("fake_count", {"radius_m": 1})
    second = log.run("fake_count", {"radius_m": 2})
    assert second.call_id == "c2"
    assert len(log.calls) == 2


# A tool that returns a ToolError is saved with ok=False.
def test_tool_error_is_saved_as_not_ok():
    call = ToolLog(FAKE_TOOLS).run("fake_broken", {})
    assert call.ok is False
    assert call.result == {"error": "database is down"}


# A made-up tool name becomes a ToolError, not a crash.
def test_unknown_tool():
    call = ToolLog(FAKE_TOOLS).run("get_weather", {})
    assert call.ok is False
    assert "unknown tool" in call.result["error"]


# Wrong argument names become a ToolError, not a crash.
def test_bad_arguments():
    call = ToolLog(FAKE_TOOLS).run("fake_count", {"radius": 500})
    assert call.ok is False
    assert "bad arguments" in call.result["error"]


# Asking for an id that was never logged gives None.
def test_get_unknown_id():
    assert ToolLog(FAKE_TOOLS).get("c9") is None
