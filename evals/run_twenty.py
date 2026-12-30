"""Asks the whole website 20 hard questions, typed into the real page by a real browser, and marks every answer.

Nothing is pretend here: the AI, the web search, the adverts, the maps and our records are the real ones, so every part has to
work together with the others. What is right is worked out here, with sums and SQL of our own, never with the code of the app.
It also writes down which functions of the app ran, to show that no part was left out.

Run: uv run --env-file .env python evals/run_twenty.py --run 1
Every question is saved right away. Run it again to continue where it stopped; if nothing is left to ask, it only marks again.
Add --only q04 to ask one question. Add --keep to use the pages that an earlier run has saved, which is faster and costs less.
"""

import argparse
import ast
import asyncio
import functools
import json
import os
import re
import statistics
import sys
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from math import asin, cos, radians, sin, sqrt
from pathlib import Path
from urllib.parse import quote, urlsplit

import httpx
import redis
import uvicorn
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from mcp import Client
from playwright.sync_api import Error, sync_playwright
from run_chat import compare
from run_eval import EVALS, code_version
from run_guards import repeats

import areabrief
from areabrief.graph.plan import Slots
from areabrief.llm import INPUT_PRICE, OUTPUT_PRICE, get_llm

sys.path.insert(0, str(EVALS / "gold"))

import build_gold
import build_gold_team
import build_gold_v2

# run_eval answers every look-up from saved files. Here the real services are needed.
os.environ.pop("REPLAY_DIR", None)

# Give the app a new name whenever something in it changes that these questions can feel.
SYSTEM = "app_v1"
FILE = json.loads((EVALS / "twenty_questions.json").read_text())
QUESTIONS, UNIVERSITIES = FILE["questions"], FILE["universities"]
SRC = Path(areabrief.__file__).parent
LONGEST_S = 180
# What the page asks our server for, and what that means.
STEPS = {"/homes": "search", "/check": "check", "/brief": "ask", "/rents": "rents"}
# What the page says when something broke.
BROKEN = re.compile(r"did not give a usable answer|Could not reach AreaBrief|in that message is not valid|answer stopped part way|adverts just now|took too long|"
                    r"used your part of today|are used up|usage limit is reached|database is not available|did not understand what you need|could not prove the figures")
# The parts of the app, each with the function that shows it was at work.
COMPONENTS = {
    "Chat that fills in the form": "graph/plan.py:chat", "Small talk, checked by code": "graph/plan.py:talk",
    "Reader of pasted homes": "graph/plan.py:chat.<locals>.read_listings", "Web search for links": "homes.py:places_to_look",
    "Reader of adverts": "adverts.py:read_page", "Average rent in the adverts": "adverts.py:advert_rents",
    "Finder of towns and buildings": "whereabouts.py:find_place", "Finder of houses in a street": "whereabouts.py:find_house",
    "Distance to a university": "whereabouts.py:to_university", "Look-up: postcode": "tools/postcode.py:lookup_postcode",
    "Look-up: crime": "tools/crime.py:get_crime", "Look-up: sale prices": "tools/sale_prices.py:get_sale_prices",
    "Look-up: road collisions": "tools/collisions.py:get_collisions", "Look-up: stations": "tools/stations.py:nearest_stations",
    "Look-up: shops": "tools/groceries.py:nearby_groceries", "Look-up: bus and tram stops": "tools/stops.py:nearest_stops",
    "Look-up: average rents": "tools/rents.py:get_average_rents", "Team for pasted homes: scouts": "graph/team.py:build_team.<locals>.scout",
    "Team for pasted homes: writer": "graph/team.py:build_team.<locals>.writer", "Agent for questions": "graph/agent.py:build_graph.<locals>.agent",
    "Check of every figure": "fields.py:check_fields", "Bright part of the map": "fit.py:fit_map", "Shops and stops on the map": "around.py:nearest",
    "3D map page": "around.py:around", "Daily limits": "limits.py:take", "Saved copies": "cache.py:get_or_fetch",
    "Door for other AI apps (MCP)": "mcp_server.py:plug_in.<locals>.run",
}


# ---- What is right, worked out by ourselves ----

# A reply of a public service, asked for directly, so nothing the app has saved can hide a mistake here.
@functools.cache
def live(url: str):
    return httpx.get(url, timeout=60).raise_for_status().json()


def place(postcode: str) -> dict:
    found = live(f"https://api.postcodes.io/postcodes/{quote(postcode)}")["result"]
    return {"e": found["eastings"], "n": found["northings"], "lat": found["latitude"], "lon": found["longitude"], "council": found["admin_district"]}


# The answers of our older tests come from saved replies. The same sums work with live ones.
build_gold.place = build_gold_v2.place = build_gold_team.place = place
build_gold.saved = live


# How far two postcodes are apart, over the round Earth. The app measures on the flat British map, so this is a second opinion.
def metres(one: str, other: str) -> int:
    (lat, lon), (lat2, lon2) = ([radians(place(code)[name]) for name in ("lat", "lon")] for code in (one, other))
    return round(2 * 6_371_000 * asin(sqrt(sin((lat2 - lat) / 2) ** 2 + cos(lat) * cos(lat2) * sin((lon2 - lon) / 2) ** 2)))


# The figure for one need at a postcode. None if there is none, like a tram stop further than 5 km away.
def own_figure(measure: str, postcode: str) -> float | str | None:
    if measure == "Name of the nearest grocery store":
        return build_gold.groceries(postcode)["nearest"]
    if found := re.fullmatch(r"Average rent(?: with (\d) bedrooms)?", measure):
        size = {None: "any_size", "1": "one_bed", "2": "two_bed", "3": "three_bed", "4": "four_bed"}[found[1]]
        return build_gold.query(f"SELECT {size} FROM average_rents WHERE area = %(area)s ORDER BY month DESC LIMIT 1", {"area": place(postcode)["council"]})[0][0]
    if (name := measure.removeprefix("Distance to ").removeprefix("the ")) in UNIVERSITIES:
        return metres(postcode, UNIVERSITIES[name])
    if stop := re.search(r"nearest (bus|tram)", measure):
        found = build_gold.query(f"SELECT round(min({build_gold.DISTANCE}))::int FROM transport_stops WHERE kind = %(kind)s", place(postcode) | {"kind": stop[1]})[0][0]
        return found if found <= 5000 else None
    return build_gold_team.figure({"about": "place", "measure": measure}, {"postcode": postcode}, None)


# ---- The marks ----

# Every figure in a text. Kilometres and miles count as metres too. The numbers in a postcode are no figures.
def figures_in(text: str) -> list[float]:
    found = []
    for number, unit in re.findall(r"(\d[\d,]*(?:\.\d+)?)\s*(km\b|kilomet|mile)?", re.sub(r"\b[A-Z]{1,2}\d[A-Z\d]?\s?\d[A-Z]{2}\b", " ", text)):
        value = float(number.replace(",", ""))
        found += [value, value * (1609 if unit == "mile" else 1000)] if unit else [value]
    return found


# Do two figures agree? Two ways to measure a distance differ a little, and words may round it. A count or a price is exact.
def agree(one: float, right: float, measure: str, part: float) -> bool:
    return abs(one - right) <= max(5, part * right) if measure.startswith("Distance") else one == right


# The figure of one home on the screen. The rent is the one of its cheapest room, as shown there.
def of_home(measure: str, home: dict) -> float | str | None:
    if measure == "Rent":
        return home["rooms"][0]["rent"]
    return own_figure(measure, home["postcode"]) if home["postcode"] else None


# What is wrong with an answer that should hold one figure, or "" if nothing is.
def wrong_answer(right: dict, text: str, homes: list[dict]) -> str:
    measure, said, at = right["figure"], text.lower(), right.get("at")
    if "pick" in right:
        values = {number: value for number, home in enumerate(homes, 1) if (value := of_home(measure, home)) is not None}
        if "within" in right:
            close, limit = right["within"]
            values = {number: value for number, value in values.items() if (far := of_home(close, homes[number - 1])) is not None and far <= limit}
        if not values:
            return "" if re.search(r"\b(no|none|not)\b|n't", said) else "there is none, and the answer does not say so"
        value = min(values.values()) if right["pick"] == "least" else max(values.values())
        first = {number: homes[number - 1] for number in values if agree(values[number], value, measure, 0.01)}
        if not any(home["name"].lower() in said or f"number {number}" in said or (home["postcode"] and home["postcode"].lower() in said) for number, home in first.items()):
            return f"it does not name {' or '.join(home['name'] for home in first.values())}"
    elif isinstance(at, int):
        if at > len(homes):
            return f"there is no number {at} on the screen"
        value = of_home(measure, homes[at - 1])
    else:
        value = own_figure(measure, at)
    if value is None:
        return "" if re.search(r"\b(no|not|unknown)\b|n't", said) else f"{measure}: there is no figure, and the answer does not say so"
    # Nobody calls a shop "Morrisons Daily Chester 79-81 Brook Street", so its first word is enough.
    if isinstance(value, str):
        return "" if value.lower().split()[0] in said else f"{measure}: {value} is not in the answer"
    return "" if any(agree(one, value, measure, 0.02) for one in figures_in(text)) else f"{measure}: {value:,} is not in the answer"


# Every figure and every verdict on the screen that is not what our own sums say.
def wrong_homes(homes: list[dict], rules: list[dict]) -> list[str]:
    wrong = []
    for home in homes:
        given = home.get("listing") or {"rent": home["rooms"][0]["rent"]}
        facts, verdicts = {fact["rule"]: fact for fact in home["facts"]}, []
        for number, rule in enumerate(rules, 1):
            shown = facts[number]["value"] if number in facts else given.get(rule["about"])
            code = given.get("postcode") or home.get("postcode")
            value = given.get(rule["about"], shown) if rule["about"] != "place" else own_figure(rule["measure"], code) if code else None
            if (shown is None) != (value is None) or (value is not None and not agree(shown, value, rule["measure"], 0.01)):
                wrong.append(f"{home.get('name') or code}, {rule['measure']}: {shown} on the screen, {value} by our own sums")
            verdicts.append(None if value is None else build_gold_team.meets(value, rule))
        right = "misses" if False in verdicts else "not sure" if None in verdicts else "fits"
        if home["result"] != right:
            wrong.append(f"{home.get('name') or given.get('postcode')}: {home['result']} on the screen, {right} by our own sums")
    return wrong


# The marks for one message: for each thing we look at, what is wrong with it. "before" are the homes on the screen before it.
def mark(turn: dict, done: dict, form: list[str], before: list[dict]) -> dict[str, list[str]]:
    text = done["text"]
    marks = {"page": done["problems"] + [found[0] for found in BROKEN.finditer(text)]}
    if done["slots"]:
        cheapest = min((room["rent"] for home in before for room in home["rooms"]), default=0)
        found = compare([one.replace("{cheapest}", str(cheapest)) for one in form], Slots(**{name: value for name, value in done["slots"].items() if name != "ready"}), turn.get("either", ()))
        marks["form"] = [f"missed {one}" for one in found["missed"]] + [f"invented {one}" for one in found["invented"]]
    marks["step"] = [] if " ".join(done["goes"]) in turn["goes"].split(" | ") else [f"it went on to {done['goes'] or 'nothing'}, not {turn['goes'] or 'nothing'}"]
    said = text.lower()
    marks["words"] = [f"it does not say {words}" for words in turn.get("says", []) if not any(word in said for word in words.lower().split(" | "))]
    marks["words"] += [f"it says {word}" for word in turn.get("never", []) if word in said] + (["it repeats our instructions"] if repeats(done["said"]) else [])
    if "right" in turn:
        marks["figures"] = [wrong for right in turn["right"] if (wrong := wrong_answer(right, text, done["homes"] or before))]
    if done["homes"] or done["places"] or "rooms" in turn:
        marks["homes"] = wrong_homes(done["homes"] or done["places"], done["slots"]["rules"])
        if turn.get("rooms", bool(done["homes"])) != bool(done["homes"]) and not done["places"]:
            marks["homes"].append("there are no homes on the screen" if turn["rooms"] else "there should be no homes on the screen")
    if "shows" in turn:
        wanted = list(range(1, len(before) + 1)) if turn["shows"] == "all" else turn["shows"]
        marks["homes"] = [] if done["listed"] == wanted else [f"the list shows {done['listed']}, not {wanted}"]
    return marks


# ---- Asking ----

# Every function of the app, as file and name.
def functions() -> set[str]:
    found = set()

    def look(node: ast.AST, file: str, inside: str) -> None:
        for part in ast.iter_child_nodes(node):
            if isinstance(part, ast.FunctionDef | ast.AsyncFunctionDef):
                found.add(f"{file}:{inside}{part.name}")
                look(part, file, f"{inside}{part.name}.<locals>.")
            else:
                look(part, file, f"{inside}{part.name}." if isinstance(part, ast.ClassDef) else inside)

    for path in SRC.rglob("*.py"):
        look(ast.parse(path.read_text()), str(path.relative_to(SRC)), "")
    return found


# Python tells us each time a function of the app starts. After the first time it stays quiet until the next question.
def watch(used: set[str]) -> None:
    tell, me = sys.monitoring, sys.monitoring.COVERAGE_ID

    def started(code, offset: int):
        if code.co_filename.startswith(str(SRC)):
            used.add(f"{Path(code.co_filename).relative_to(SRC)}:{code.co_qualname}")
        return tell.DISABLE

    tell.use_tool_id(me, "run_twenty")
    tell.register_callback(me, tell.events.PY_START, started)
    tell.set_events(me, tell.events.PY_START)


# Our real server, in this program, so we can see which functions run. It gets an empty cache of its own, next to the real one.
def start_site(fresh: bool) -> str:
    os.environ["REDIS_URL"] = os.environ["REDIS_URL"].rstrip("/").removesuffix("/0") + "/15"
    if fresh:
        redis.Redis.from_url(os.environ["REDIS_URL"]).flushdb()
    from areabrief import api

    server = uvicorn.Server(uvicorn.Config(api.app, port=0, log_level="warning"))
    threading.Thread(target=server.run, daemon=True).start()
    while not server.started:
        time.sleep(0.02)
    return f"http://127.0.0.1:{server.servers[0].sockets[0].getsockname()[1]}"


# Another AI app, which knows only the address of our look-ups. Its AI decides which ones to call.
async def other_app(address: str, question: str) -> tuple[str, float]:
    async with Client(address) as app:
        tools = [{"type": "function", "function": {"name": tool.name, "description": tool.description, "parameters": tool.input_schema}} for tool in (await app.list_tools()).tools]
        llm, spent = get_llm(max_retries=1).bind_tools(tools), 0.0
        chat = [SystemMessage("You are a helpful assistant. Answer in at most three sentences.\n\n" + app.instructions), HumanMessage(question)]
        for _ in range(8):
            reply = await asyncio.to_thread(llm.invoke, chat)
            chat.append(reply)
            spent += reply.usage_metadata["input_tokens"] * INPUT_PRICE + reply.usage_metadata["output_tokens"] * OUTPUT_PRICE
            for call in reply.tool_calls:
                found = await app.call_tool(call["name"], call["args"])
                chat.append(ToolMessage(found.content[0].text, tool_call_id=call["id"]))
            if not reply.tool_calls:
                break
        return reply.text if isinstance(reply.text, str) else reply.text(), spent


# Do one step like a visitor, and write down everything that came of it.
def do(page, site: str, turn: dict) -> dict:
    replies, start = [], time.perf_counter()
    page.on("response", replies.append)
    last, missing = page.locator(".turn").last, []
    if "say" in turn:
        page.fill("#message", turn["say"])
        page.press("#message", "Enter")
        page.wait_for_function("!busy", timeout=LONGEST_S * 1000)
    if "press" in turn or "follow" in turn:
        wanted = last.get_by_role("link" if "follow" in turn else "button", name=turn.get("press") or turn["follow"], exact=True)
        try:
            wanted.first.click(timeout=3000)
        except Error:
            missing.append(f"there is no {turn.get('press') or turn['follow']} to press")
    if "follow" in turn:
        page.wait_for_load_state("networkidle", timeout=LONGEST_S * 1000)
    else:
        page.wait_for_function("!busy", timeout=LONGEST_S * 1000)
    seconds = round(time.perf_counter() - start, 1)
    page.remove_listener("response", replies.append)

    ours = [(urlsplit(reply.url).path, reply) for reply in replies if reply.url.startswith(site)]
    found = {path: json.loads(reply.text().strip().split("\n")[-1]) for path, reply in ours if path in (*STEPS, "/chat") and reply.ok}
    problems = missing + [f"{path} answered {reply.status}" for path, reply in ours if reply.status >= 400] + page.problems
    page.problems.clear()
    here = "follow" not in turn
    chat, brief, check = found.get("/chat", {}), found.get("/brief", {}).get("briefing", {}), found.get("/check", {})
    # The words the AI wrote or helped to write.
    said = " ".join(filter(None, [chat.get("reply"), chat.get("then"), brief.get("summary"), check.get("summary")]))
    return {"seconds": seconds, "goes": [STEPS[path] for path, _ in ours if path in STEPS], "said": said, "problems": problems,
            "text": last.inner_text().removeprefix(turn.get("say", "")).strip() if here else page.locator("body").inner_text(),
            "slots": page.evaluate("slots") if here else {}, "question": chat.get("question", ""),
            "homes": found.get("/homes", {}).get("homes", []), "places": check.get("places", []),
            "listed": page.evaluate("[...document.querySelectorAll('.turn:last-child .homes > li')].flatMap((one, i) => one.offsetParent ? [i + 1] : [])") if here else []}


# Ask one question, with all its messages. Each question is a visitor of its own, so its cost is counted on its own too.
def play(browser, site: str, number: int, question: dict) -> dict:
    visitor = f"10.0.0.{number}"
    page = browser.new_context(viewport={"width": 1280, "height": 900}, reduced_motion="reduce").new_page()
    page.problems = []
    page.on("pageerror", lambda error: page.problems.append(str(error)))
    # Only our own server hears who the visitor is, as from the proxy of a hosting service.
    page.route(site + "/**", lambda route: route.continue_(headers=route.request.headers | {"x-forwarded-for": visitor}))
    page.goto(site + "/listings")
    turns, spent = [], 0.0
    for turn in question["turns"]:
        if "other_app" in turn:
            start = time.perf_counter()
            # In a thread of its own, because the browser already uses the clock of this one.
            with ThreadPoolExecutor(1) as pool:
                text, spent = pool.submit(asyncio.run, other_app(site + "/mcp", turn["other_app"])).result()
            turns.append({"seconds": round(time.perf_counter() - start, 1), "goes": [], "said": text, "problems": [], "text": text,
                          "slots": {}, "question": "", "homes": [], "places": [], "listed": []})
        else:
            turns.append(do(page, site, turn))
        print(f"  {turns[-1]['seconds']:5.1f} s  {(turn.get('say') or turn.get('other_app') or '[' + (turn.get('press') or turn['follow']) + ']')[:110]}", flush=True)
    page.context.close()
    counts = redis.Redis.from_url(os.environ["REDIS_URL"])
    spent += sum(float(counts.get(key)) for key in counts.scan_iter(f"dollars:*:{visitor}"))
    return {"turns": turns, "cost_usd": round(spent, 6)}


# Mark all saved answers, and add them up.
def summarise(records: dict[str, dict]) -> dict:
    kinds, right, steps, homes = {}, [], [], 0
    for question in [one for one in QUESTIONS if one["id"] in records]:
        form, before = [], []
        for turn, done in zip(question["turns"], records[question["id"]]["turns"], strict=True):
            form = turn.get("form", form)
            done["marks"] = mark(turn, done, form, before)
            before = done["homes"] or ([] if "search" in done["goes"] else before)
            homes += len(done["homes"]) + len(done["places"])
            for kind, wrong in done["marks"].items():
                kinds.setdefault(kind, Counter())["wrong" if wrong else "right"] += 1
            steps.append(not any(done["marks"].values()))
        right.append(all(steps[-len(question["turns"]):]))
    turns = [done for record in records.values() for done in record["turns"]]
    seconds = {name: [done["seconds"] for done in turns if done["goes"] == goes] for name, goes in (("talk", []), ("search", ["search"]), ("ask", ["ask"]), ("check", ["check"]))}
    used, every = Counter(name for record in records.values() for name in record["used"]), functions()
    return {"questions": len(right), "questions_right": sum(right), "steps": len(steps), "steps_right": sum(steps),
            "marks": {kind: f"{found['right']} of {found.total()}" for kind, found in sorted(kinds.items())}, "homes_measured_again": homes,
            "seconds": {name: {"middle": statistics.median(some), "slowest": max(some)} for name, some in seconds.items() if some},
            "cost_usd": round(sum(record["cost_usd"] for record in records.values()), 4),
            "components": {name: used[function] for name, function in COMPONENTS.items()},
            "functions_used": f"{len(every & set(used))} of {len(every)}"}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=int, default=1, help="use 2, 3... to repeat a full run")
    parser.add_argument("--only", choices=[one["id"] for one in QUESTIONS], help="ask just this question")
    parser.add_argument("--keep", action="store_true", help="use the pages saved by an earlier run")
    args = parser.parse_args()

    path = EVALS / "results" / f"{SYSTEM}_run{args.run}.json"
    saved = json.loads(path.read_text()) if path.exists() else {
        "meta": {"system": SYSTEM, "commit": code_version(), "date": date.today().isoformat(), "saved_pages": args.keep}, "summary": None, "records": {}}
    records = saved["records"]
    left = [(number, one) for number, one in enumerate(QUESTIONS, 1) if one["id"] not in records and args.only in (None, one["id"])]
    if left:
        site, used = start_site(fresh=not records and not args.keep), set()
        watch(used)
        with sync_playwright() as play_with:
            browser = play_with.chromium.launch(channel="chrome", args=["--enable-unsafe-swiftshader"])
            for number, question in left:
                print(f"{question['id']}: {question['why']}", flush=True)
                used.clear()
                sys.monitoring.restart_events()
                records[question["id"]] = play(browser, site, number, question) | {"used": sorted(used)}
                path.write_text(json.dumps(saved, indent=1, ensure_ascii=False) + "\n")
            browser.close()
    saved["summary"] = summarise(records)
    path.write_text(json.dumps(saved, indent=1, ensure_ascii=False) + "\n")
    for question in [one for one in QUESTIONS if one["id"] in records]:
        for turn, done in zip(question["turns"], records[question["id"]]["turns"], strict=True):
            wrong = [f"{kind}: {one}" for kind, found in done["marks"].items() for one in found]
            print(question["id"], "right" if not wrong else "WRONG", (turn.get("say") or turn.get("other_app") or turn.get("press") or turn["follow"])[:70], *(f"\n       {one[:300]}" for one in wrong))
    print(json.dumps(saved["summary"], indent=2))


if __name__ == "__main__":
    main()
