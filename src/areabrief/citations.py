# Checks that every fact in the answer really came from a logged tool call.
# Plain code, no LLM: the same answer always gets the same result.
from typing import Any

from pydantic import BaseModel

from areabrief.schemas import Briefing
from areabrief.toollog import ToolLog


# The check result for one finding.
class CitationCheck(BaseModel):
    claim: str
    call_id: str
    passed: bool
    reason: str | None = None  # why it failed; None when it passed


# Turn a value into a number if it is one, so 5073, 5073.0 and "5,073" all match.
# Returns None for anything that is not a number.
def _as_number(value: Any) -> float | None:
    # True and False count as 1 and 0 in Python, which would cause false matches.
    if isinstance(value, bool):
        return None
    if isinstance(value, int | float):
        return float(value)
    if isinstance(value, str):
        try:
            return float(value.replace(",", "").replace("£", "").strip())
        except ValueError:
            return None
    return None


# Collect every single value inside a tool result, however deeply nested.
# Dict keys are included too, so a category name like "violent-crime" can be cited.
def _leaves(data: Any) -> list[Any]:
    if isinstance(data, dict):
        found = list(data.keys())
        for item in data.values():
            found += _leaves(item)
        return found
    if isinstance(data, list):
        found = []
        for item in data:
            found += _leaves(item)
        return found
    return [data]


# Does the finding's value appear somewhere in the tool result?
# Numbers must be equal (commas and "£" ignored). Text must match exactly, ignoring case.
def value_in_result(value: float | str, result: dict[str, Any]) -> bool:
    leaves = _leaves(result)
    number = _as_number(value)
    if number is not None:
        return any(_as_number(leaf) == number for leaf in leaves)
    text = str(value).strip().lower()
    return any(isinstance(leaf, str) and leaf.strip().lower() == text for leaf in leaves)


# Check every finding in the answer against the tool log.
def check_citations(briefing: Briefing, log: ToolLog) -> list[CitationCheck]:
    checks = []
    for finding in briefing.findings:
        call = log.get(finding.call_id)
        if call is None:
            reason = "unknown call_id"
        elif not call.ok:
            reason = "cited call returned an error"
        elif not value_in_result(finding.value, call.result):
            reason = "value not found in the call's result"
        else:
            reason = None
        checks.append(
            CitationCheck(claim=finding.claim, call_id=finding.call_id, passed=reason is None, reason=reason)
        )
    return checks
