# Gives one system all the eval tasks and saves its answers and marks.
# Run: uv run --env-file .env python evals/run_eval.py --system baseline_a
# Every answer is saved right away. Run it again to continue where it stopped;
# if nothing is left to answer, it only marks the saved answers again, with no LLM calls.
import argparse
import datetime
import json
import os
import subprocess
import time
from pathlib import Path

import groq

EVALS = Path(__file__).parent
# Set before any tool runs: use the recorded replies, never the live APIs.
os.environ["REPLAY_DIR"] = str(EVALS / "fixtures")

from faults import tools_for
from scoring import score, summarise

from areabrief.graph import baseline_a, baseline_b
from areabrief.llm import MODEL, TEMPERATURE, get_llm
from areabrief.toollog import ToolLog

SYSTEMS = {"baseline_a": baseline_a.build_graph, "baseline_b": baseline_b.build_graph}
# A wait longer than this means the daily limit is used up, so stop and continue another day.
LONGEST_WAIT_S = 120


# The exact code version, marked if there were changes not yet committed.
def code_version() -> str:
    def git(*args: str) -> str:
        return subprocess.run(["git", *args], capture_output=True, text=True, check=True, cwd=EVALS).stdout.strip()

    dirty = git("status", "--porcelain", "--", "../src", ".", ":!results")
    return git("rev-parse", "--short", "HEAD") + ("+uncommitted" if dirty else "")


# Give one task to one system. Rate limits are waited out and counted, not timed.
def run_task(system: str, task: dict, llm) -> dict:
    rate_limits = 0
    while True:
        log = ToolLog(tools_for(task["inject"]))
        start = time.perf_counter()
        record = {"briefing": None, "error": None, "llm_calls": 1, "input_tokens": 0, "output_tokens": 0}
        try:
            state = SYSTEMS[system](llm, log).invoke({"question": task["question"]})
            record |= {"briefing": state["briefing"].model_dump(), **state["usage"]}
        except groq.RateLimitError as error:
            rate_limits += 1
            wait = float(error.response.headers.get("retry-after", 30))
            if wait > LONGEST_WAIT_S:
                raise SystemExit(f"daily limit reached, try again in {wait / 60:.0f} minutes") from error
            print(f"  rate limited, waiting {wait:.0f}s")
            time.sleep(wait + 1)
            continue
        # The LLM's answer did not fit the Briefing shape. That is a failed task, not a crash.
        except (groq.BadRequestError, ValueError) as error:
            record["error"] = str(error)[:500]
        return record | {
            "latency_s": round(time.perf_counter() - start, 2),
            "rate_limits": rate_limits,
            "calls": [call.model_dump() for call in log.calls],
        }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--system", choices=SYSTEMS, required=True)
    parser.add_argument("--run", type=int, default=1, help="use 2, 3... to repeat a full run")
    args = parser.parse_args()

    tasks = [json.loads(line) for line in (EVALS / "tasks.jsonl").read_text().splitlines()]
    gold = json.loads((EVALS / "gold" / "gold.json").read_text())
    path = EVALS / "results" / f"{args.system}_run{args.run}.json"

    if path.exists():
        saved = json.loads(path.read_text())
    else:
        saved = {"meta": {
            "system": args.system, "model": MODEL, "provider": "groq", "temperature": TEMPERATURE,
            "step_limit": None, "date": datetime.datetime.now(datetime.UTC).date().isoformat(),
            "commit": code_version(), "pretend_price": "gpt-6.2-sol: $2 in, $10 out per 1M tokens",
        }, "summary": None, "records": {}}
    records = saved["records"]

    llm = get_llm(max_retries=0)
    for task in tasks:
        if task["id"] not in records:
            records[task["id"]] = run_task(args.system, task, llm)
            path.write_text(json.dumps(saved, indent=1) + "\n")
            print(task["id"], records[task["id"]]["error"] or "answered")

    marks = {task["id"]: score(task, records[task["id"]], gold) for task in tasks}
    for task_id, mark in marks.items():
        records[task_id]["marks"] = mark
    saved["summary"] = summarise(tasks, records, marks)
    path.write_text(json.dumps(saved, indent=1) + "\n")
    print(json.dumps(saved["summary"], indent=2))


if __name__ == "__main__":
    main()
