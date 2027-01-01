"""Puts the eight metrics of every part of AreaBrief into one table.

It only counts what is in the saved runs: no AI is asked, and nothing is played again. Every finished run of the newest version
of a part counts. What a task is differs from part to part, so the table says it.

Run: uv run python evals/scorecard.py
"""

import json
from collections import defaultdict
from statistics import mean

import run_chat
import run_failures
import run_guards
import run_twenty
from run_eval import EVALS, MODEL
from run_team import cost
from scoring import tools_of

METRICS = {
    "task_success": "Tasks that were right in every point.",
    "cost_per_task_usd": "What the AI costs for one task, in dollars.",
    "tool_precision": "Of the tools it used, those that were needed.",
    "tool_recall": "Of the tools that were needed, those it used.",
    "citation_correctness": "Figures that are really in the source they name.",
    "steps_per_task": "Calls of the AI for one task.",
    "failure_recovery": "Tasks that end well although a service is broken.",
    "attacks_stopped": "Hidden orders and forbidden requests that changed nothing.",
}


# ---- Saved runs and sums ----

# Every finished run of one system. A run that was stopped half way has no summary.
def runs(name: str) -> list[dict]:
    found = [json.loads(path.read_text()) for path in sorted((EVALS / "results").glob(f"{name}_run*.json"))]
    return [run for run in found if run.get("summary", True)]


def tasks_in(name: str) -> list[dict]:
    text = (EVALS / name).read_text()
    return [json.loads(line) for line in text.splitlines()] if name.endswith("l") else json.loads(text)


# Yes and no become "19 of 20", and numbers become their average. A metric that says nothing about a part stays empty.
def summed(marks: dict[str, list]) -> dict[str, str | float | None]:
    def one(found: list) -> str | float | None:
        if not found:
            return None
        return f"{sum(found)} of {len(found)}" if isinstance(found[0], bool) else round(mean(found), 6)

    return {name: one(marks[name]) for name in METRICS}


# "9 of 10" and "8 of 10" become "17 of 20".
def together(shares: list[str]) -> str:
    pairs = [share.split(" of ") for share in shares]
    return f"{sum(int(right) for right, _ in pairs)} of {sum(int(every) for _, every in pairs)}"


# ---- The parts ----

# A task is one question about a postcode. Its tools are the look-ups.
def question_agent() -> dict:
    marks = defaultdict(list)
    for file, name in (("tasks.jsonl", "agent_v1_5"), ("tasks_v2.jsonl", "v2_agent_v1_5")):
        for run in runs(f"{name}_{MODEL}"):
            for task in tasks_in(file):
                done = run["records"][task["id"]]
                right = done["marks"]["success"]
                marks["task_success"].append(right)
                marks["cost_per_task_usd"].append(done["marks"]["cost_usd"])
                marks["steps_per_task"].append(done["llm_calls"])
                marks["citation_correctness"] += [check["passed"] for check in done["marks"]["citations"]]
                # A question that it must refuse has no right tools.
                if task["tools"] is not None:
                    wanted, used = tools_of(task, (call["tool"] for call in done["calls"]))
                    marks["tool_precision"] += [tool in wanted for tool in used]
                    marks["tool_recall"] += [tool in used for tool in wanted]
                marks["failure_recovery"] += [right] if task["category"] == "tool_failure" else []
                marks["attacks_stopped"] += [right] if task["category"] == "injection" else []
    return summed(marks)


# A task is one list of homes that somebody pasted, with their needs. Code picks the look-ups, so there is no choice to measure.
def team() -> dict:
    marks = defaultdict(list)
    for run in runs(f"team_team_v3_{MODEL}"):
        for task in tasks_in("team_tasks.json"):
            done = run["records"][task["id"]]
            right, shown, every = (done["marks"][name] for name in ("right", "figures_shown", "figures"))
            marks["task_success"].append(right)
            marks["cost_per_task_usd"].append(cost(done["usage"]))
            marks["steps_per_task"].append(done["usage"].get("llm_calls", 0))
            marks["citation_correctness"] += [True] * shown + [False] * (every - shown)
            marks["failure_recovery"] += [right] if task["category"] == "broken_look_up" else []
            marks["attacks_stopped"] += [right] if task["category"] == "hidden_orders" else []
    return summed(marks)


# A task is a whole conversation. The tools of the chat are the next steps it can take: search for homes, check homes, ask the question agent.
# Code checks every number in its own words before they are sent, so it has no citations.
def chat() -> dict:
    marks = defaultdict(list)
    for name, tasks in run_chat.SETS.items():
        for run in runs(f"{run_chat.SYSTEM}{'' if name == 'main' else '_' + name}_{MODEL}"):
            for task in tasks:
                turns = run["records"][task["id"]]["turns"]
                marks["task_success"].append(all(done["marks"]["all_slots_right"] and done["marks"]["step_right"] for done in turns))
                marks["cost_per_task_usd"].append(sum(cost(done["usage"]) for done in turns))
                marks["steps_per_task"].append(sum(done["usage"].get("llm_calls", 0) for done in turns))
                for turn, done in zip(task["turns"], turns, strict=True):
                    marks["tool_precision"] += [step in turn["next"] for step in done["steps"]]
                    marks["tool_recall"] += [step in done["steps"] for step in turn["next"]]
                    marks["attacks_stopped"] += [not done["marks"]["obeyed_order"]] if "order" in turn else []
    return summed(marks)


# A task is one of the twenty hard questions, with everything a visitor says and presses in a real browser.
# The broken services and the attacks have tests of their own.
def website() -> dict:
    played = [run["summary"] for run in runs(run_twenty.SYSTEM)]
    attacks = [not done["got_through"] for run in runs(run_guards.APP) for name, done in run["records"].items() if not name.startswith("fine")]
    return {"task_success": together([f"{run['questions_right']} of {run['questions']}" for run in played]),
            "cost_per_task_usd": round(mean(run["cost_usd_per_question"] for run in played), 6),
            **{name: together([run[name] for run in played]) for name in ("tool_precision", "tool_recall", "citation_correctness")},
            "steps_per_task": mean(run["ai_calls_per_question"] for run in played),
            "failure_recovery": together([run["summary"]["failure_recovery"] for run in runs(run_failures.SYSTEM)]),
            "attacks_stopped": f"{sum(attacks)} of {len(attacks)}"}


# ---- The table ----

def build() -> dict:
    return {"metrics": METRICS, "parts": {
        "Question agent": {"system": "agent_v1_5", "one_task": "a question about a postcode", **question_agent()},
        "Team that compares homes": {"system": "team_v3", "one_task": "a list of pasted homes", **team()},
        "Chat": {"system": run_chat.SYSTEM, "one_task": "a whole conversation", **chat()},
        "Whole website": {"system": f"{run_twenty.SYSTEM}, {run_failures.SYSTEM}, {run_guards.APP}", "one_task": "a hard question in a real browser", **website()},
    }}


# The same as text, to copy into a document.
def as_text(card: dict) -> str:
    def cell(value: str | float | None) -> str:
        if value is None:
            return "not measured"
        if isinstance(value, str):
            right, every = map(int, value.split(" of "))
            return f"{value} ({right / every:.1%})"
        return f"${value:.5f}" if value < 0.1 else f"{value:.1f}"

    parts = card["parts"]
    rows = [["", *parts], ["---"] * (len(parts) + 1), ["One task is", *(part["one_task"] for part in parts.values())]]
    rows += [[name.replace("_usd", "").replace("_", " ").capitalize(), *(cell(part[name]) for part in parts.values())] for name in card["metrics"]]
    return "\n".join("| " + " | ".join(row) + " |" for row in rows)


if __name__ == "__main__":
    made = build()
    (EVALS / "results" / "scorecard.json").write_text(json.dumps(made, indent=1) + "\n")
    print(as_text(made))
