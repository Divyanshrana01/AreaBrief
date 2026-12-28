# The web door to the agent. Run: uv run --env-file .env uvicorn areabrief.api:app
import json
import re
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Annotated

import openai
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel, StringConstraints

from areabrief.around import around
from areabrief.graph.agent import build_graph, route_after_agent, route_after_postcodes
from areabrief.llm import MODEL, get_llm
from areabrief.schemas import ToolError
from areabrief.toollog import ToolLog

WEB = Path(__file__).parent / "web"
PAGE = WEB / "index.html"
# shortcut: read from the repo folder, so a hosted copy must include evals/ too.
EVALS = Path(__file__).parents[2] / "evals"
# What the test page shows: the questions, how their result files start, and the version of each system.
# "unseen" is the first try at the harder questions. "harder" is the same questions after fixing what that try showed.
# The script here uses the same writer and figure check as the agent, so only the choice of look-ups differs.
SETS = {
    "unseen": ("tasks_v2.jsonl", "v2_", {"baseline_b": "baseline_b_3", "agent": "agent_v1_3"}),
    "harder": ("tasks_v2.jsonl", "v2_", {"baseline_b": "baseline_b_5", "agent": "agent_v1_5"}),
    "first": ("tasks.jsonl", "", {"baseline_a": "baseline_a", "baseline_b": "baseline_b_5", "agent": "agent_v1_5"}),
}
# Stop a question that is still being worked on after this long. A normal one takes 5 to 15 seconds.
LONGEST_ANSWER_S = 90

app = FastAPI(title="AreaBrief")


# The request body. The length limits stop blank or very long text from using up LLM requests.
class Question(BaseModel):
    question: Annotated[str, StringConstraints(strip_whitespace=True, min_length=3, max_length=500)]


@app.get("/")
def page() -> FileResponse:
    return FileResponse(PAGE)


# The page that shows how the project was tested.
@app.get("/tested")
def tested_page() -> FileResponse:
    return FileResponse(WEB / "results.html")


# Example questions for the front page. Some carry a saved answer, so they open without the LLM.
@app.get("/examples")
def examples() -> FileResponse:
    return FileResponse(WEB / "examples.json")


# The test questions and how each system did, read straight from the saved result files.
@app.get("/results")
def results() -> dict:
    return {name: read_results(*parts) for name, parts in SETS.items()}


def read_results(tasks_file: str, prefix: str, versions: dict[str, str]) -> dict:
    tasks = [json.loads(line) for line in (EVALS / tasks_file).read_text().splitlines()]
    questions = [{key: task[key] for key in ("id", "category", "question")} | {"answers": {}}
                 for task in tasks]
    systems = {}
    for name, saved_as in versions.items():
        paths = sorted((EVALS / "results").glob(f"{prefix}{saved_as}_{MODEL}_run*.json"))
        # A run with no summary is not finished. Leave it out, because part of a run can mislead.
        runs = [run for run in (json.loads(path.read_text()) for path in paths) if run["summary"]]
        systems[name] = {
            "right": [sum(record["marks"]["success"] for record in run["records"].values()) for run in runs],
            "cost_usd": [run["summary"]["cost_per_task_usd"] for run in runs],
            "p95_s": [run["summary"]["p95_latency_s"] for run in runs],
        }
        for question in questions:
            records = [run["records"][question["id"]] for run in runs]
            if not records:
                continue
            # Show a wrong answer if there is one, so a failure is never hidden behind a good run.
            shown = next((record for record in records if not record["marks"]["success"]), records[0])
            answer = shown["briefing"] or {"summary": "No usable answer."}
            question["answers"][name] = {
                "right": sum(record["marks"]["success"] for record in records),
                "runs": len(records),
                "text": answer.get("clarification") or answer.get("refusal_reason") or answer["summary"],
            }
    return {"systems": systems, "questions": questions}


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


# Map points and quick facts for one postcode. Database only, so it costs no LLM requests.
@app.get("/around")
def map_data(postcode: Annotated[str, Query(min_length=5, max_length=10)]) -> dict:
    result = around(postcode)
    if isinstance(result, ToolError):
        raise HTTPException(404, result.error)
    return result


# Run the agent once and report each step as it happens, so the page can show the work live.
# The last event is the answer (with its citation checks and every tool call) or an error.
def events(question: str) -> Iterator[dict]:
    # shortcut: the look-ups misread Northern Ireland's map grid, remove this once they can handle it.
    if re.search(r"\bBT\d", question, re.IGNORECASE):
        yield {"event": "error", "message": "AreaBrief does not cover Northern Ireland yet."}
        return
    log = ToolLog()
    start = time.monotonic()
    state: dict = {}
    shown = 0  # how many tool results have been sent so far
    try:
        graph = build_graph(get_llm(max_retries=1), log)
        # "updates" gives us what each node changed, right after that node finishes.
        for update in graph.stream({"question": question}, stream_mode="updates"):
            for node, change in update.items():
                state |= change
                asked = node == "read_postcodes" and route_after_postcodes(state) == "tools"
                if asked or (node == "agent" and route_after_agent(state) == "tools"):
                    wanted = [{"tool": c["name"], "args": c["args"]} for c in state["messages"][-1].tool_calls]
                    yield {"event": "looking", "calls": wanted}
                elif node == "agent":
                    yield {"event": "writing"}
                elif node == "tools":
                    yield {"event": "found", "calls": [call.model_dump() for call in log.calls[shown:]]}
                    shown = len(log.calls)
            # Checked after every step, so a slow question cannot keep making new AI calls.
            if "citations" not in state and time.monotonic() - start >= LONGEST_ANSWER_S:
                yield {"event": "error", "message": "This question took too long, so it was stopped. Try a shorter one."}
                return
    except openai.RateLimitError:
        yield {"event": "error", "message": "The language model's usage limit is reached. "
                                            "The map and the saved answers still work."}
        return
    # The model's reply was cut off or not in the expected shape, or the service could not be reached.
    except (openai.APIError, openai.LengthFinishReasonError, openai.ContentFilterFinishReasonError, ValueError):
        yield {"event": "error", "message": "The language model did not give a usable answer. Try again."}
        return
    # Any other OpenAI error here means the client could not start, which happens when the key is missing.
    except openai.OpenAIError:
        yield {"event": "error", "message": "The OpenAI API key is missing. Add OPENAI_API_KEY to the .env file."}
        return
    yield {
        "event": "answer",
        "briefing": state["briefing"].model_dump(),
        "checks": [check.model_dump() for check in state["citations"]],
        "calls": [call.model_dump() for call in log.calls],
    }


# Sends one JSON object per line. The reply has already started when an LLM error happens,
# so errors arrive as an event, not as a status code.
# FastAPI runs a plain (not async) generator in a thread, so slow LLM calls do not block other requests.
@app.post("/brief")
def brief(body: Question) -> StreamingResponse:
    lines = (json.dumps(event) + "\n" for event in events(body.question))
    return StreamingResponse(lines, media_type="application/x-ndjson")
