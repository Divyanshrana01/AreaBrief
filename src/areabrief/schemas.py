# Pydantic checks that data has the right fields and types.
import re
from typing import Annotated

from pydantic import AfterValidator, BaseModel

# Words that an AI writes for the reader. The website has no long dashes, so they become commas.
Prose = Annotated[str, AfterValidator(lambda text: re.sub(r"\s*\u2014\s*", ", ", text))]


# What every tool returns when something goes wrong.
# The model reads this message and can react, instead of the whole run crashing.
class ToolError(BaseModel):
    error: str


# One fact in the answer, tied to the tool call that proves it.
class Finding(BaseModel):
    claim: str  # the fact in words, like "Crimes in the last 12 months"
    value: float | int | str  # the number or name itself, copied from the tool result
    unit: str | None = None  # like "GBP" or "metres", if the value has one
    call_id: str  # which logged tool call this came from, like "c3"
    source: str  # the dataset name, like "data.police.uk"


# The agent's whole final answer.
class Briefing(BaseModel):
    question: str
    postcodes: list[str]
    findings: list[Finding]
    summary: Prose  # a short written answer built only from the findings
    caveats: list[Prose]  # limits the reader must know, like "distance is straight-line"
    refused: bool = False  # True when the agent should not answer, like "is this area safe?"
    refusal_reason: Prose | None = None
    clarification: Prose | None = None  # a question back to the user, like "which postcode in CH1?"


# A finding that also names the exact field it came from, so code can check it.
class FieldFinding(Finding):
    field: str  # like "years.2024.median", copied from the tool result


# The answer the agent's writer gives. The baselines still use the plain Briefing.
class FieldBriefing(Briefing):
    findings: list[FieldFinding]
