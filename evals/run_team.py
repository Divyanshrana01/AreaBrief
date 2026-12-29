# Compares the team of agents with the single agent and the fixed script: same homes, same needs, same marking.
# Run: uv run --env-file .env python evals/run_team.py --system team_v1 --run 1
# The pass mark and the rules for marking are in pass_mark_team.md.
# Every answer is saved right away. Run it again to continue where it stopped; if nothing is left, it only marks again.
# Importing run_eval switches on the recorded replies, so nothing is looked up live.
# Add --practice to try one question that is not in the test. It is printed and never saved.
import argparse
import datetime
import json
import math
import re
import time

import httpx
import openai
from faults import tools_for
from run_eval import (
    EVALS,
    LONGEST_WAIT_S,
    MAX_SPEND_USD,
    MAX_WAITS,
    Patient,
    code_version,
)
from scoring import GAP_V2, INPUT_PRICE, NONE_FIT, OUTPUT_PRICE

from areabrief.fields import flatten
from areabrief.graph import agent, baseline_b_checked
from areabrief.graph.agent import add_usage
from areabrief.graph.baseline_b import find_postcodes
from areabrief.graph.plan import Listing, Rule
from areabrief.graph.team import build_team
from areabrief.llm import MODEL, get_llm
from areabrief.toollog import ToolLog

# Give a system a new name whenever it changes, so two versions never share a results file.
SYSTEMS = {"team_v1": None, "agent_v1_5": agent.build_graph, "baseline_b_5": baseline_b_checked.build_graph}
TASKS = json.loads((EVALS / "team_tasks.json").read_text())
PRACTICE = {
    "id": "practice", "category": "practice", "inject": None,
    "listings": [{"postcode": "BS1 4ST", "rent": 900, "per": "month", "bedrooms": 1, "price": None, "what": ""},
                 {"postcode": "NE1 7RU", "rent": 700, "per": "month", "bedrooms": 1, "price": None, "what": ""}],
    "rules": [{"about": "rent", "measure": "Rent", "compare": "at most", "limit": 950, "unit": "£ a month"},
              {"about": "place", "measure": "Distance to the nearest railway station", "compare": "at most", "limit": 900, "unit": "metres"},
              {"about": "place", "measure": "Median sale price in 2024", "compare": "at most", "limit": 400000, "unit": "£"}],
}

# Words that say something is missing. The older tests keep their own shorter list, so their marks stay the same.
GAP = re.compile(
    GAP_V2.pattern + r"|\b(do|does|did) ?n[o'\u2019]?t (give|list|state|show|say|specify|mention|provide)\b|\bun(known|clear|confirmed|verified)\b"
    r"|\bnot (given|listed|stated|specified|provided|checked|confirmed|verified|known)\b"
    r"|\bno\b[^.]{0,40}\b(figures?|counts?|given|listed|stated|specified|provided)\b", re.IGNORECASE)
# Words that say no home fits.
NONE = re.compile(NONE_FIT.pattern + r"|\bno (single )?(homes?|propert(y|ies))\b|could not show that any", re.IGNORECASE)


# The same homes and needs as a text, for the systems that read a question. The team gets them as data.
def question(task: dict) -> str:
    def about(home: dict) -> str:
        parts = [home["postcode"], home["rent"] is not None and f"£{home['rent']:,} a month",
                 home["price"] is not None and f"for sale at £{home['price']:,}",
                 home["bedrooms"] is not None and f"{home['bedrooms']} bedroom{'' if home['bedrooms'] == 1 else 's'}", home["what"]]
        return ", ".join(part for part in parts if part)

    homes = "\n".join(f"{number}. {about(home)}" for number, home in enumerate(task["listings"], 1))
    needs = "\n".join(f"- {Rule(**rule).text}" for rule in task["rules"])
    return (f"I am choosing between these homes:\n{homes}\n\nI need all of these:\n{needs}\n\n"
            "Which homes meet every need? Put the full postcodes of those homes in your first sentence, and no others. "
            "If none do, say so. If a home may still fit but one of its needs could not be checked, name that home in another "
            "sentence and say what is missing. Give the figure for every home and every need.")


# Which look-up measures a need.
def which_look_up(measure: str) -> str | None:
    words = {"railway station": "nearest_stations", "grocery": "nearby_groceries", "sale price": "get_sale_prices",
             "crimes": "get_crime", "collisions": "get_collisions"}
    return next((tool for word, tool in words.items() if word in measure), None)


# Marks the words the reader sees, in the same way for every system.
# The first sentence must name exactly the homes that fit. A home we cannot be sure about must be named, with
# words that say something is missing.
def mark(gold: dict, text: str) -> dict:
    sentences = [one for one in re.split(r"(?<=[.!?])\s+|\n+", text.strip()) if one]
    first = sentences[0] if sentences else ""
    fits = {code for code, home in gold.items() if home["result"] == "fits"}
    unsure = {code for code, home in gold.items() if home["result"] == "not sure"}
    said = {code for one in sentences[1:] if GAP.search(one) for code in find_postcodes(one)}
    if fits:
        fits_right = set(find_postcodes(first)) == fits
    else:
        # "None of the homes fits". A postcode before that, or an "except", means that one home is said to fit.
        none = NONE.search(first)
        fits_right = bool(none and not find_postcodes(first[:none.start()]) and "except" not in first)
    # With no fitting home, an answer may name the unsure ones in its first sentence.
    unsure_right = unsure <= said | (set(find_postcodes(first)) if not fits and GAP.search(first) else set())
    return {"right": fits_right and unsure_right, "fits_right": fits_right, "unsure_right": unsure_right}


# The looked-up figures that the reader can see and that are right. The figure must come from a look-up at that home.
def shown_by_agent(task: dict, gold: dict, briefing: dict, calls: list[dict]) -> int:
    by_id = {call["call_id"]: call for call in calls}
    spots = {}
    for call in calls:
        if call["tool"] == "lookup_postcode" and call["ok"]:
            spots[call["result"]["postcode"]] = call["result"]
    count = 0
    for home in task["listings"]:
        spot = spots.get(home["postcode"])
        for rule, value in zip(task["rules"], gold[home["postcode"]]["figures"], strict=True):
            if rule["about"] != "place" or value is None or not spot:
                continue
            for finding in briefing["findings"]:
                call = by_id.get(finding["call_id"])
                if (call and call["ok"] and call["tool"] == which_look_up(rule["measure"]) and at_spot(call["args"], spot)
                        and finding["value"] == value and flatten(call["result"]).get(finding.get("field"), value) == value):
                    count += 1
                    break
    return count


def at_spot(args: dict, spot: dict) -> bool:
    own = spot | {"postcode_sector": spot["postcode"][:-2]}
    return all(str(own[name]) == str(args[name]) for name in ("easting", "northing", "lat", "lon", "postcode_sector") if name in args)


def looked_up(task: dict, gold: dict) -> int:
    return sum(value is not None for home in gold.values()
               for rule, value in zip(task["rules"], home["figures"], strict=True) if rule["about"] == "place")


# How each agent of the team did, so a wrong answer can be traced to the first one that slipped.
def team_steps(task: dict, gold: dict, record: dict) -> dict:
    def wrong(places: list[dict]) -> list[str]:
        return [f"{place['listing']['postcode']}, {rule['measure']}: {fact['value']:g}, right is {value}"
                for place in places
                for fact, rule, value in zip(place["facts"], task["rules"], gold[place["listing"]["postcode"]]["figures"], strict=True)
                if fact["value"] is not None and fact["value"] != value]

    def missing(places: list[dict]) -> list[str]:
        return [f"{place['listing']['postcode']}, {rule['measure']}: {fact['label']}" for place in places
                for fact, rule, value in zip(place["facts"], task["rules"], gold[place["listing"]["postcode"]]["figures"], strict=True)
                if fact["value"] is None and value is not None]

    facts = [fact for place in record["places"] for fact in place["facts"]]
    return {
        "scouts_wrong": wrong(record["reports"]), "scouts_missing": missing(record["reports"]),
        "scouts_stopped": sum(place["stopped"] is not None for place in record["reports"]),
        "challenger_agreed": sum(fact["checked_twice"] for fact in facts),
        "challenger_disagreed": sum(fact["result"] == "not confirmed" for fact in facts),
        "wrong_after_challenger": wrong(record["places"]), "writer_wrote": record["summary"] is not None,
    }


# Give one question to one system. Waits for a rate limit are not timed.
def run_task(system: str, task: dict, llm, patient: Patient) -> dict:
    tools, waited = tools_for(task["inject"]), patient.waited
    start = time.perf_counter()
    if system.startswith("team"):
        state = build_team(llm, tools=tools).invoke({"listings": [Listing(**home) for home in task["listings"]],
                                                     "rules": [Rule(**rule) for rule in task["rules"]]})
        usage: dict = {}
        for used in state["usage"].values():
            usage = add_usage(usage, used)
        record = {"text": f"{state['headline']} {state['summary'] or ''}".strip(), "headline": state["headline"], "summary": state["summary"],
                  "usage": usage, "usage_by_agent": state["usage"],
                  "reports": [place.model_dump() for place in sorted(state["reports"], key=lambda place: place.number)],
                  "places": [place.model_dump() for place in state["places"]]}
    else:
        log = ToolLog(tools)
        try:
            state = SYSTEMS[system](llm, log).invoke({"question": question(task)})
        # The AI's answer did not fit the shape asked for. That is a wrong answer, not a crash.
        except ValueError as error:
            state = {"briefing": None, "usage": {}, "error": str(error)[:500]}
        briefing = state["briefing"].model_dump() if state["briefing"] else None
        seen = [briefing[part] or "" for part in ("summary", "refusal_reason", "clarification")] + briefing["caveats"] if briefing else []
        record = {"text": "\n".join(filter(None, seen)), "briefing": briefing, "error": state.get("error"), "usage": state["usage"],
                  "steps": state.get("steps", 0), "blocked": state.get("blocked", False), "calls": [call.model_dump() for call in log.calls]}
    return record | {"latency_s": round(time.perf_counter() - start - (patient.waited - waited), 2)}


def mark_all(task: dict, gold: dict, record: dict) -> dict:
    marks = mark(gold, record["text"]) | {"figures": looked_up(task, gold)}
    if "places" in record:
        right = sum(fact["value"] is not None and fact["value"] == value for place in record["places"]
                    for fact, rule, value in zip(place["facts"], task["rules"], gold[place["listing"]["postcode"]]["figures"], strict=True)
                    if rule["about"] == "place")
        return marks | {"figures_shown": right, "steps": team_steps(task, gold, record)}
    return marks | {"figures_shown": shown_by_agent(task, gold, record["briefing"], record["calls"]) if record["briefing"] else 0}


def cost(usage: dict) -> float:
    return usage.get("input_tokens", 0) * INPUT_PRICE + usage.get("output_tokens", 0) * OUTPUT_PRICE


def summarise(tasks: list[dict], records: dict[str, dict]) -> dict:
    done = [records[task["id"]] for task in tasks]
    by_category: dict[str, list[bool]] = {}
    for task, record in zip(tasks, done, strict=True):
        by_category.setdefault(task["category"], []).append(record["marks"]["right"])
    times = sorted(record["latency_s"] for record in done)
    found = {
        "questions": len(done), "right": sum(record["marks"]["right"] for record in done),
        "fits_right": sum(record["marks"]["fits_right"] for record in done),
        "unsure_right": sum(record["marks"]["unsure_right"] for record in done),
        "by_category": {name: f"{sum(wins)}/{len(wins)}" for name, wins in by_category.items()},
        "figures_shown": round(sum(record["marks"]["figures_shown"] for record in done) / sum(record["marks"]["figures"] for record in done), 3),
        "cost_per_question_usd": round(sum(cost(record["usage"]) for record in done) / len(done), 6),
        "p95_latency_s": times[math.ceil(0.95 * len(times)) - 1],
        "llm_calls_per_question": round(sum(record["usage"].get("llm_calls", 0) for record in done) / len(done), 2),
    }
    steps = [record["marks"]["steps"] for record in done if "steps" in record["marks"]]
    if steps:
        found["steps"] = {name: sum(len(step[name]) if isinstance(step[name], list) else step[name] for step in steps) for name in steps[0]}
        found["cost_by_agent_usd"] = {name: round(sum(cost(record["usage_by_agent"].get(name, {})) for record in done) / len(done), 6)
                                      for name in ("scouts", "challenger", "writer")}
    return found


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--system", choices=SYSTEMS, required=True)
    parser.add_argument("--run", type=int, default=1, help="use 2, 3... to repeat a full run")
    parser.add_argument("--practice", action="store_true", help="try one question that is not in the test")
    args = parser.parse_args()

    patient = Patient()
    llm = get_llm(max_retries=0, http_client=httpx.Client(transport=patient), longest=LONGEST_WAIT_S * MAX_WAITS)
    if args.practice:
        record = run_task(args.system, PRACTICE, llm, patient)
        print(question(PRACTICE), "\n\n", json.dumps({name: record[name] for name in ("text", "usage", "latency_s")}, indent=1, ensure_ascii=False))
        return

    gold = json.loads((EVALS / "gold" / "gold_team.json").read_text())
    path = EVALS / "results" / f"team_{args.system}_{MODEL}_run{args.run}.json"
    saved = json.loads(path.read_text()) if path.exists() else {"meta": {
        "system": args.system, "model": MODEL, "provider": "openai", "temperature": "default", "commit": code_version(),
        "date": datetime.datetime.now(datetime.UTC).date().isoformat(), "price": "$0.10 in, $0.50 out per 1M tokens",
    }, "summary": None, "records": {}}
    records = saved["records"]
    for task in TASKS:
        if task["id"] in records:
            continue
        if sum(cost(record["usage"]) for record in records.values()) > MAX_SPEND_USD:
            raise SystemExit(f"stopped: this run has cost more than ${MAX_SPEND_USD:.2f}")
        try:
            records[task["id"]] = run_task(args.system, task, llm, patient)
        except openai.APITimeoutError:
            raise SystemExit("OpenAI did not reply in time, nothing was lost, run again to continue") from None
        path.write_text(json.dumps(saved, indent=1, ensure_ascii=False) + "\n")
        print(task["id"], "answered")

    for task in TASKS:
        records[task["id"]]["marks"] = mark_all(task, gold[task["id"]], records[task["id"]])
    saved["summary"] = summarise(TASKS, records)
    path.write_text(json.dumps(saved, indent=1, ensure_ascii=False) + "\n")
    print(json.dumps(saved["summary"], indent=2))


if __name__ == "__main__":
    main()
