# The web door to the agent. Run: uv run --env-file .env uvicorn areabrief.api:app
import html
import json
import re
import time
from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager
from functools import partial
from pathlib import Path
from typing import Annotated

import openai
import psycopg
from anyio import to_thread
from fastapi import Depends, FastAPI, HTTPException, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import (
    FileResponse,
    HTMLResponse,
    JSONResponse,
    StreamingResponse,
)
from pydantic import BaseModel, Field, StringConstraints

from areabrief import mcp_server
from areabrief.adverts import MOST_HOMES, advert_rents, find_homes, in_short
from areabrief.around import around, nearest
from areabrief.db import get_connection
from areabrief.fit import fit_map
from areabrief.graph.agent import build_graph, route_after_agent, route_after_postcodes
from areabrief.graph.plan import (
    MAX_LISTINGS,
    MAX_RULES,
    Listing,
    Rule,
    Slots,
    chat,
    is_student,
)
from areabrief.graph.team import build_team, next_step, table
from areabrief.homes import PlacesToLook, places_to_look
from areabrief.limits import VISITOR, LimitReached, visitor_of
from areabrief.llm import MODEL, get_llm
from areabrief.schemas import ToolError
from areabrief.toollog import ToolLog
from areabrief.whereabouts import (
    MOST_PLACES,
    campuses,
    centre_of,
    each_place,
    for_map,
    spot_of,
    town_of,
)

WEB = Path(__file__).parent / "web"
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
# So many requests can be worked on at the same time. The usual 40 are soon full, because one that waits for the AI
# takes seconds, and then even the front page has to wait.
AT_ONCE = 200
# Without these tables most answers would only say that something was not found.
TABLES = ["rail_stations", "transport_stops", "grocery_stores", "collisions", "price_paid", "average_rents", "street_numbers"]


# Runs when the server starts.
@asynccontextmanager
async def at_start(app: FastAPI) -> AsyncIterator[None]:
    to_thread.current_default_thread_limiter().total_tokens = AT_ONCE
    # Other AI apps can use our look-ups at /mcp.
    plug = mcp_server.web_app()
    app.routes[:] = [route for route in app.routes if route.path != "/mcp"] + plug.routes
    async with plug.router.lifespan_context(plug):
        yield


# Remember who is asking, so everything that costs money counts for them.
# Behind the proxy of a hosting service, set FORWARDED_ALLOW_IPS to its address, or all visitors look like one.
async def who_asks(request: Request) -> None:
    VISITOR.set(visitor_of(request.client.host if request.client else "unknown"))


app = FastAPI(title="AreaBrief", lifespan=at_start, dependencies=[Depends(who_asks)])


# The request body. The length limits stop blank or very long text from using up LLM requests.
class Question(BaseModel):
    question: Annotated[str, StringConstraints(strip_whitespace=True, min_length=3, max_length=500)]


# One chat message, with the hidden form so far, what we said last, the last results in short, and the chat before that.
class Message(BaseModel):
    message: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=6000)]
    slots: Slots = Slots()
    asked: Annotated[str, StringConstraints(max_length=3000)] = ""
    seen: Annotated[str, StringConstraints(max_length=8000)] = ""
    history: Annotated[str, StringConstraints(max_length=6000)] = ""


# What the page sends to check the homes. The shapes check every part again.
class Confirmed(BaseModel):
    listings: Annotated[list[Listing], Field(min_length=1, max_length=MAX_LISTINGS)]
    rules: Annotated[list[Rule], Field(min_length=1, max_length=MAX_RULES)]


# Say what is wrong with a request, but do not repeat it. The usual answer does, and then it crashes on half a letter or on NaN,
# because JSON cannot hold them.
@app.exception_handler(RequestValidationError)
def refuse(request: Request, error: RequestValidationError) -> JSONResponse:
    return JSONResponse({"detail": [{key: one[key] for key in ("type", "loc", "msg")} for one in error.errors()]}, 422)


# One web page. A link preview needs full web addresses, so put the address of this site into the page.
# That address comes from the visitor's request, so make it safe before it goes into HTML.
def web_page(name: str, request: Request) -> HTMLResponse:
    site = html.escape(str(request.base_url).rstrip("/"))
    return HTMLResponse((WEB / name).read_text().replace("{{site}}", site))


# One file that the pages share. "no-cache" makes the browser ask each time if the file changed,
# so a new page never runs with an old copy.
def web_file(name: str, kind: str) -> FileResponse:
    return FileResponse(WEB / name, media_type=kind, headers={"Cache-Control": "no-cache"})


# The front page: one question box and the map.
@app.get("/")
def front_page(request: Request) -> HTMLResponse:
    return web_page("index.html", request)


# The page that shows how the project was tested.
@app.get("/tested")
def tested_page(request: Request) -> HTMLResponse:
    return web_page("results.html", request)


# The chat for finding and comparing homes.
@app.get("/listings")
def listings_page(request: Request) -> HTMLResponse:
    return web_page("listings.html", request)


# The files that the pages share: the design system, small helpers with day and night view, how our street map looks,
# and the pictures for link previews, the browser tab and the opening.
FILES = {
    "style.css": "text/css", "shared.js": "text/javascript", "map.js": "text/javascript", "preview.jpg": "image/jpeg",
    "icon.svg": "image/svg+xml", "opening-day.webp": "image/webp", "opening-night.webp": "image/webp",
}
for _name, _kind in FILES.items():
    app.get("/" + _name)(partial(web_file, _name, _kind))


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


# For a hosting service, to know if this copy of the app can take visitors: the database answers and has data.
@app.get("/health")
def health() -> dict[str, str]:
    try:
        with get_connection() as conn:
            filled = conn.execute("SELECT " + " AND ".join(f"EXISTS (SELECT FROM {table})" for table in TABLES)).fetchone()[0]
    except psycopg.errors.UndefinedTable:
        filled = False
    except (psycopg.Error, KeyError):
        raise HTTPException(503, "The database does not answer. Check DATABASE_URL.") from None
    if not filled:
        raise HTTPException(503, "The database has no data yet. Run the load scripts first.")
    return {"status": "ok"}


# Map points and quick facts for one postcode. Database only, so it costs no LLM requests.
@app.get("/around")
def map_data(postcode: Annotated[str, Query(min_length=5, max_length=10)]) -> dict:
    result = around(postcode)
    if isinstance(result, ToolError):
        raise HTTPException(404, result.error)
    return result


# The nearest shop and station of up to 8 postcodes, for the map of the chat. Much smaller than the answer above.
@app.get("/nearest")
def nearest_spots(postcode: Annotated[list[Annotated[str, StringConstraints(max_length=10)]], Query(min_length=1, max_length=MOST_HOMES)]) -> dict:
    result = nearest(postcode)
    if isinstance(result, ToolError):
        raise HTTPException(503, result.error)
    return result


# Plain words for a failure. Our own errors already have them.
def what_went_wrong(error: Exception) -> str:
    if isinstance(error, RuntimeError):
        return str(error)
    if isinstance(error, openai.RateLimitError):
        return "The language model's usage limit is reached. The map and the saved answers still work."
    if isinstance(error, openai.APIConnectionError):
        return "The language model cannot be reached just now. Try again in a minute."
    # The model's reply was cut off or not in the expected shape.
    if isinstance(error, openai.APIError | openai.LengthFinishReasonError | openai.ContentFilterFinishReasonError | ValueError):
        return "The language model did not give a usable answer. Try again."
    # Any other OpenAI error here means the client could not start, which happens when the key is missing.
    return "The OpenAI API key is missing. Add OPENAI_API_KEY to the .env file."


# The answer to a visitor when something failed: 429 for too much in one day, 503 for something that does not work now.
def sorry(error: Exception) -> HTTPException:
    return HTTPException(429 if isinstance(error, LimitReached) else 503, what_went_wrong(error))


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
    except (openai.OpenAIError, ValueError) as error:
        yield {"event": "error", "message": what_went_wrong(error)}
        return
    yield {
        "event": "answer",
        "briefing": state["briefing"].model_dump(),
        "checks": [check.model_dump() for check in state["citations"]],
        "calls": [call.model_dump() for call in log.calls],
        # The universities it measured to, for the map.
        "campuses": campuses(f"Distance to {call.args['place']}" for call in log.calls if call.tool == "distance_to" and call.ok),
    }


# Sends one JSON object per line. The reply has already started when an LLM error happens,
# so errors arrive as an event, not as a status code.
# FastAPI runs a plain (not async) generator in a thread, so slow LLM calls do not block other requests.
@app.post("/brief")
def brief(body: Question) -> StreamingResponse:
    lines = (json.dumps(event) + "\n" for event in events(body.question))
    return StreamingResponse(lines, media_type="application/x-ndjson")


# One turn of the chat. Nothing is looked up here: "steps" tells the page what to fetch next.
@app.post("/chat")
def chat_turn(body: Message) -> dict:
    try:
        turn = chat(get_llm(max_retries=1), body.slots, body.message, body.asked, body.seen, body.history)
    except openai.OpenAIError as error:
        raise sorry(error) from None
    return {name: value for name, value in turn._asdict().items() if name != "usage"} | {"slots": turn.slots.model_dump()}


# Links to websites with homes in the town on the form. This uses up to 2 web searches and no AI.
@app.post("/places")
def places(slots: Slots) -> PlacesToLook:
    if not slots.where:
        raise HTTPException(422, "Say which town or area you want to live in first.")
    try:
        # No website names your postcode, so search for its town.
        towns = dict.fromkeys(town_of(place) or place for place in each_place(slots.where)[:MOST_PLACES])
        return places_to_look(slots.model_copy(update={"where": " or ".join(towns)}))
    except (openai.OpenAIError, RuntimeError) as error:
        raise sorry(error) from None


# Real homes to rent that fit the form: regular homes for everyone, and rooms in student housing for students. This opens
# the pages of the sites, so it takes longer than /places.
@app.post("/homes")
def homes(slots: Slots) -> dict:
    if not slots.where:
        raise HTTPException(422, "Say which town or area you want to live in first.")
    # The places themselves, the university they named, and where all needs nearby are met, so the map has something to show
    # without any homes too. Where they study or work is on the map too, even if they do not have to live near it.
    places = each_place(slots.where)[:MOST_PLACES]
    marks = {"places": [mark for place in places if (mark := for_map(place))],
             "campuses": campuses([*(rule.measure for rule in slots.rules), *slots.about_you])}
    # The bright area starts at the first place and has to reach the others. If they are too far apart, there is none.
    middle, others = centre_of(places[0]), [mark["centre"] for mark in marks["places"][1:]]
    # The lists we read are all of homes to rent.
    if slots.deal != "rent":
        return {"homes": [], "read": False, "fit": fit_map(slots.rules, middle, others)} | marks
    try:
        # Only the pages of the student sites need an AI.
        found = find_homes(get_llm(max_retries=1) if is_student(slots) else None, slots)
    except (openai.OpenAIError, RuntimeError) as error:
        raise sorry(error) from None
    fit = fit_map(slots.rules, middle, [home.centre for home in found.homes if home.centre] + others)
    return found.model_dump() | marks | {"read": True, "student": is_student(slots), "seen": in_short(found, slots), "fit": fit}


# What homes usually cost in the adverts we can read, for someone who asks what rents are like in a place. The form is only
# needed to know if they are a student.
class RentQuestion(BaseModel):
    place: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=60)]
    bedrooms: Annotated[int, Field(ge=0, le=20)] | None = None
    slots: Slots = Slots()


@app.post("/rents")
def rents(body: RentQuestion) -> dict:
    if not any(town_of(place) for place in each_place(body.place)):
        raise HTTPException(422, f"I could not find which town {body.place} is in.")
    try:
        # Only the pages of the student sites need an AI.
        texts, failed = advert_rents(get_llm(max_retries=1) if is_student(body.slots) else None, body.place, body.bedrooms)
    except (openai.OpenAIError, RuntimeError) as error:
        raise sorry(error) from None
    return {"texts": texts, "failed": failed}


# Run the team once. Each scout's steps and each finished listing are reported as they happen.
def team_events(confirmed: Confirmed) -> Iterator[dict]:
    state: dict = {}
    try:
        steps = build_team(get_llm(max_retries=1)).stream(dict(confirmed), stream_mode=["custom", "updates"])
        for kind, update in steps:
            if kind == "custom":
                yield {"event": "looking", **update}
                continue
            for node, change in update.items():
                state |= change
                if node == "scout":
                    yield {"event": "place", "place": change["reports"][0].model_dump()}
                elif node == "challenger":
                    yield {"event": "writing"}
    except openai.OpenAIError as error:
        yield {"event": "error", "message": what_went_wrong(error)}
        return
    text, chips = next_step(state["places"], confirmed.rules)
    shown = [place for place in state["places"] if place.centre]
    fit = fit_map(confirmed.rules, spot_of(shown[0].listing.postcode), [place.centre for place in shown]) if shown else None
    yield {"event": "answer", "headline": state["headline"], "summary": state["summary"], "next": text, "chips": chips,
           "seen": table(state["places"], confirmed.rules), "places": [place.model_dump() for place in state["places"]],
           "campuses": campuses(rule.measure for rule in confirmed.rules), "fit": fit and fit.model_dump()}


@app.post("/check")
def check(body: Confirmed) -> StreamingResponse:
    lines = (json.dumps(event) + "\n" for event in team_events(body))
    return StreamingResponse(lines, media_type="application/x-ndjson")
