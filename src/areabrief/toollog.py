# The receipt book for one run: every tool call gets an id and a saved copy of what it returned.
import time
from collections.abc import Callable
from typing import Any

from langsmith import trace
from pydantic import BaseModel

from areabrief.schemas import ToolError
from areabrief.tools import TOOLS


# One saved tool call.
# shortcut: does not record whether the reply came from the Redis cache, add it when tracing needs it.
class ToolCall(BaseModel):
    call_id: str  # like "c1", "c2", in the order the calls happened
    tool: str
    args: dict[str, Any]
    result: dict[str, Any]  # the tool's reply as plain data
    ok: bool  # False when the tool returned a ToolError
    latency_ms: int


# Runs tools and keeps a record of each call. Make a new one for every run.
class ToolLog:
    # tools can be swapped for fake ones in tests, so no database or internet is needed.
    def __init__(self, tools: dict[str, Callable[..., BaseModel]] = TOOLS):
        self.tools = tools
        self.calls: list[ToolCall] = []

    # Run one tool by name, save the call, and return the saved record.
    def run(self, tool: str, args: dict[str, Any]) -> ToolCall:
        call_id = f"c{len(self.calls) + 1}"
        start = time.perf_counter()

        # Shows the look-up as its own step in LangSmith. Does nothing when tracing is off.
        with trace(tool, run_type="tool", inputs=args) as step:
            # The LLM picks the name and arguments, so both can be wrong.
            # Turn those mistakes into a ToolError the LLM can read, instead of crashing the run.
            if tool not in self.tools:
                output: BaseModel = ToolError(error=f"unknown tool: {tool}")
            else:
                try:
                    output = self.tools[tool](**args)
                except TypeError as error:
                    output = ToolError(error=f"bad arguments for {tool}: {error}")
            step.end(outputs=output.model_dump(), error=output.error if isinstance(output, ToolError) else None)

        record = ToolCall(
            call_id=call_id,
            tool=tool,
            args=args,
            result=output.model_dump(),
            ok=not isinstance(output, ToolError),
            latency_ms=round((time.perf_counter() - start) * 1000),
        )
        self.calls.append(record)
        return record

    # Find a saved call by its id, or None if there is no such call.
    def get(self, call_id: str) -> ToolCall | None:
        return next((call for call in self.calls if call.call_id == call_id), None)
