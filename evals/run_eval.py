# Gives one system all the eval tasks and saves its answers and marks.
# Run: uv run --env-file .env python evals/run_eval.py --system baseline_b_2
# Every answer is saved right away. Run it again to continue where it stopped;
# if nothing is left to answer, it only marks the saved answers again, with no LLM calls.
# Add --set v2 for the second, harder set of questions.
import argparse
import datetime
import json
import os
import subprocess
import time
from pathlib import Path

import httpx
import openai

EVALS = Path(__file__).parent
# Set before any tool runs: use the recorded replies, never the live APIs.
os.environ["REPLAY_DIR"] = str(EVALS / "fixtures")
# Scored runs make thousands of AI calls. The results files hold every answer, so send nothing to LangSmith:
# the free plan has 5,000 traces a month. This name wins over the ones in .env.
os.environ["LANGSMITH_TRACING_V2"] = "false"

from faults import tools_for
from scoring import INPUT_PRICE, OUTPUT_PRICE, score, summarise

from areabrief.graph import agent, baseline_a, baseline_b, baseline_b_checked
from areabrief.llm import MODEL, get_llm
from areabrief.toollog import ToolLog

# A system gets a new name whenever it changes, so two versions never share a results file.
# baseline_b_2 is the same script with the clearer sale price note. agent_v1_2 had that and the new prompts.
# baseline_b_3 was the script with the agent's writer and figure check.
# agent_v1_3 was the same as agent_v1_2, but code looks up the postcodes before the LLM starts.
# baseline_b_4 and agent_v1_4 stopped trusting a figure about a place that is written in the question.
# baseline_b_5 and agent_v1_5 also answer for the good places when one postcode is bad.
SYSTEMS = {"baseline_a": baseline_a.build_graph, "baseline_b_2": baseline_b.build_graph,
           "baseline_b_5": baseline_b_checked.build_graph,
           "agent_v1_5": agent.build_graph}
# A wait longer than this means the daily limit is used up, so stop and continue another day.
LONGEST_WAIT_S = 120
# Give up after this many short waits in a row, so a block that never lifts cannot loop for ever.
MAX_WAITS = 10
# Stop a run that has cost this much. A normal run of 40 questions costs a few cents.
MAX_SPEND_USD = 0.50


# The exact code version, marked if there were changes not yet committed.
def code_version() -> str:
    def git(*args: str) -> str:
        return subprocess.run(["git", *args], capture_output=True, text=True, check=True, cwd=EVALS).stdout.strip()

    dirty = git("status", "--porcelain", "--", "../src", ".", ":!results")
    return git("rev-parse", "--short", "HEAD") + ("+uncommitted" if dirty else "")


# Waits out a rate limit and resends only the blocked LLM call, so finished calls are not repeated.
class Patient(httpx.HTTPTransport):
    hits = 0
    waited = 0.0

    def handle_request(self, request):
        for _ in range(MAX_WAITS):
            reply = super().handle_request(request)
            if reply.status_code != 429:
                return reply
            # The same code also means the paid credit is used up. Waiting would never end.
            if "insufficient_quota" in reply.read().decode():
                raise SystemExit("the OpenAI credit is used up, nothing was lost, add credit and run again")
            wait = float(reply.headers.get("retry-after", 30))
            if wait > LONGEST_WAIT_S:
                raise SystemExit(f"daily limit reached, try again in {wait / 60:.0f} minutes")
            reply.close()
            self.hits += 1
            self.waited += wait + 1
            print(f"  rate limited, waiting {wait:.0f}s")
            time.sleep(wait + 1)
        raise SystemExit(f"still blocked after {MAX_WAITS} waits, nothing was lost, run again later")


# Give one task to one system. Rate limit waits are counted, not timed.
def run_task(system: str, task: dict, llm, patient: Patient) -> dict:
    log = ToolLog(tools_for(task["inject"]))
    record = {"briefing": None, "error": None, "llm_calls": 1, "input_tokens": 0, "output_tokens": 0,
              "cached_tokens": 0}
    hits, waited = patient.hits, patient.waited
    start = time.perf_counter()
    try:
        state = SYSTEMS[system](llm, log).invoke({"question": task["question"]})
        record |= {"briefing": state["briefing"].model_dump(), **state["usage"]}
        record["steps"] = state.get("steps", 0)
        record["tries"] = state.get("tries", 1)
        record["blocked"] = state.get("blocked", False)
    # The LLM's answer did not fit the shape asked for. That is a failed task, not a crash.
    except ValueError as error:
        record["error"] = str(error)[:500]
    return record | {
        "latency_s": round(time.perf_counter() - start - (patient.waited - waited), 2),
        "rate_limits": patient.hits - hits,
        "calls": [call.model_dump() for call in log.calls],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--system", choices=SYSTEMS, required=True)
    parser.add_argument("--run", type=int, default=1, help="use 2, 3... to repeat a full run")
    parser.add_argument("--set", choices=["v1", "v2"], default="v1", help="which questions to ask")
    args = parser.parse_args()

    end = "" if args.set == "v1" else f"_{args.set}"
    tasks = [json.loads(line) for line in (EVALS / f"tasks{end}.jsonl").read_text().splitlines()]
    gold = json.loads((EVALS / "gold" / f"gold{end}.json").read_text())
    # The set comes first in the name, so the test page never mixes the two sets.
    path = EVALS / "results" / f"{end[1:] + '_' if end else ''}{args.system}_{MODEL}_run{args.run}.json"

    if path.exists():
        saved = json.loads(path.read_text())
    else:
        saved = {"meta": {
            "system": args.system, "model": MODEL, "provider": "openai", "temperature": "default",
            "step_limit": agent.MAX_STEPS if args.system.startswith("agent") else None, "date": datetime.datetime.now(datetime.UTC).date().isoformat(),
            "commit": code_version(), "price": "$0.10 in, $0.50 out per 1M tokens",
        }, "summary": None, "records": {}}
    records = saved["records"]

    patient = Patient()
    # Rate limits are waited out inside a call, so a call may last as long as the longest wait we accept.
    llm = get_llm(max_retries=0, http_client=httpx.Client(transport=patient), longest=LONGEST_WAIT_S * MAX_WAITS)
    for task in tasks:
        if task["id"] not in records:
            spent = sum(r["input_tokens"] * INPUT_PRICE + r["output_tokens"] * OUTPUT_PRICE for r in records.values())
            if spent > MAX_SPEND_USD:
                raise SystemExit(f"stopped: this run has cost ${spent:.2f}")
            try:
                records[task["id"]] = run_task(args.system, task, llm, patient)
            except openai.APITimeoutError:
                raise SystemExit("OpenAI did not reply in time, nothing was lost, run again to continue") from None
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
