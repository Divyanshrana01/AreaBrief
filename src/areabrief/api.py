# The web door to the agent. Run: uv run --env-file .env uvicorn areabrief.api:app
from pathlib import Path
from typing import Annotated

import groq
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from areabrief.around import around
from areabrief.graph.agent import build_graph
from areabrief.llm import get_llm
from areabrief.schemas import ToolError
from areabrief.toollog import ToolLog

PAGE = Path(__file__).parent / "web" / "index.html"

app = FastAPI(title="AreaBrief")


# The request body. The length limit stops very long text from using up LLM tokens.
class Question(BaseModel):
    question: str = Field(min_length=3, max_length=500)


@app.get("/")
def page() -> FileResponse:
    return FileResponse(PAGE)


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


# Run the agent once and return the answer, the citation checks and every tool call.
# A plain "def" so FastAPI runs it in a thread and the slow LLM calls do not block other requests.
@app.post("/brief")
def brief(body: Question) -> dict:
    log = ToolLog()
    try:
        state = build_graph(get_llm(max_retries=1), log).invoke({"question": body.question})
    except groq.RateLimitError as error:
        raise HTTPException(429, "The language model's usage limit is reached. Try again later.") from error
    # The model's reply was not in the expected shape, or the service could not be reached.
    except (groq.APIError, ValueError) as error:
        raise HTTPException(502, "The language model did not give a usable answer. Try again.") from error
    return {
        "briefing": state["briefing"].model_dump(),
        "checks": [check.model_dump() for check in state["citations"]],
        "calls": [call.model_dump() for call in log.calls],
    }
