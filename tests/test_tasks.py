# Checks the eval task file is well formed, so a typo cannot quietly break a scored run.
import json
from collections import Counter
from pathlib import Path

from areabrief.tools import TOOLS

TASKS_FILE = Path(__file__).parent.parent / "evals" / "tasks.jsonl"

# The planned mix of tasks per category.
PLANNED_MIX = {
    "easy": 8,
    "multi_tool": 8,
    "messy": 5,
    "tool_failure": 4,
    "out_of_scope": 4,
    "refusal": 3,
    "injection": 3,
    "stations_groceries": 3,
    "value_judgement": 2,
}

# What a system is expected to do with a task.
EXPECTED = {"answer", "clarify", "refuse", "tolerate_failure", "out_of_scope", "no_verdict"}

# The kinds of failure we can inject into a tool.
FAILURES = {"timeout", "404", "429", "empty", "injection"}


# Read every task, one JSON object per line.
def load_tasks() -> list[dict]:
    lines = TASKS_FILE.read_text().splitlines()
    return [json.loads(line) for line in lines if line.strip()]


# There are 40 tasks, split exactly as planned.
def test_task_mix():
    tasks = load_tasks()
    assert len(tasks) == 40
    assert Counter(task["category"] for task in tasks) == PLANNED_MIX


# No two tasks share an id.
def test_ids_are_unique():
    ids = [task["id"] for task in load_tasks()]
    assert len(ids) == len(set(ids))


# Every task has the same fields with sensible values.
def test_fields_are_valid():
    for task in load_tasks():
        assert set(task) == {"id", "category", "question", "postcodes", "expected", "tools", "gold", "inject", "notes"}
        assert task["question"].strip(), task["id"]
        assert task["postcodes"], task["id"]
        assert task["expected"] in EXPECTED, task["id"]
        # Tool names must be real tools, or None when tool choice is not scored.
        if task["tools"] is not None:
            assert set(task["tools"]) <= set(TOOLS), task["id"]
        # Injected failures name a real tool and a known failure kind.
        if task["inject"] is not None:
            assert task["inject"]["tool"] in TOOLS, task["id"]
            assert task["inject"]["failure"] in FAILURES, task["id"]


# A task that expects a full answer must have a gold answer to compare against.
def test_answer_tasks_have_gold():
    for task in load_tasks():
        if task["expected"] == "answer":
            assert task["gold"], task["id"]


# Every gold id used by a task has an entry in the answer key.
def test_gold_ids_exist():
    gold = json.loads((TASKS_FILE.parent / "gold" / "gold.json").read_text())
    used = {task["gold"] for task in load_tasks() if task["gold"]}
    assert used == set(gold)
    assert all("must_include" in entry for entry in gold.values())
