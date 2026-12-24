# Tests for the citation check, using a fake tool so no database or internet is needed.
from pydantic import BaseModel

from areabrief.citations import check_citations
from areabrief.schemas import Briefing, Finding, ToolError
from areabrief.toollog import ToolLog


# A result shaped like the real crime tool's reply.
class FakeCrime(BaseModel):
    total: int
    by_category: dict[str, int]
    source: str = "data.police.uk"


def fake_crime() -> FakeCrime:
    return FakeCrime(total=5073, by_category={"violent-crime": 1947, "shoplifting": 737})


def fake_broken() -> ToolError:
    return ToolError(error="API is down")


# A log with one working call (c1) and one failed call (c2).
def make_log() -> ToolLog:
    log = ToolLog({"fake_crime": fake_crime, "fake_broken": fake_broken})
    log.run("fake_crime", {})
    log.run("fake_broken", {})
    return log


# Wrap findings in a Briefing, filling the other fields with simple values.
def briefing(*findings: Finding) -> Briefing:
    return Briefing(question="q", postcodes=["CH1 2HU"], findings=list(findings), summary="s", caveats=[])


def finding(value, call_id="c1") -> Finding:
    return Finding(claim="Crimes", value=value, call_id=call_id, source="data.police.uk")


# A correct value from a real call passes.
def test_correct_finding_passes():
    [check] = check_citations(briefing(finding(5073)), make_log())
    assert check.passed is True
    assert check.reason is None


# A number the tool never returned fails.
def test_wrong_value_fails():
    [check] = check_citations(briefing(finding(5100)), make_log())
    assert check.passed is False
    assert check.reason == "value not found in the call's result"


# A call id that was never logged fails.
def test_unknown_call_id_fails():
    [check] = check_citations(briefing(finding(5073, call_id="c9")), make_log())
    assert check.passed is False
    assert check.reason == "unknown call_id"


# Citing a call that returned an error fails.
def test_failed_call_fails():
    [check] = check_citations(briefing(finding("API is down", call_id="c2")), make_log())
    assert check.passed is False
    assert check.reason == "cited call returned an error"


# Commas, "£" and int vs float do not matter for numbers.
def test_number_formats_match():
    checks = check_citations(briefing(finding("5,073"), finding(5073.0), finding("£1,947")), make_log())
    assert all(check.passed for check in checks)


# Values deep inside the result, and dict keys like category names, can be cited.
def test_nested_values_and_keys_match():
    checks = check_citations(briefing(finding(737), finding("Violent-Crime")), make_log())
    assert all(check.passed for check in checks)


# Each finding is checked on its own: one bad finding does not hide a good one.
def test_each_finding_checked_separately():
    checks = check_citations(briefing(finding(5073), finding(9999)), make_log())
    assert [check.passed for check in checks] == [True, False]
