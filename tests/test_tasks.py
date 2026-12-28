# Checks the eval task file is well formed, so a typo cannot quietly break a scored run.
import json
from collections import Counter
from pathlib import Path

from areabrief.tools import TOOLS

TASKS_FILE = Path(__file__).parent.parent / "evals" / "tasks.jsonl"

# The second set: harder questions about places the first set never used.
TASKS_V2_FILE = TASKS_FILE.with_name("tasks_v2.jsonl")
PLANNED_MIX_V2 = {"many_places": 5, "settings": 4, "follow_up": 4, "missing_data": 4, "listings": 3}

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
def load_tasks(path: Path = TASKS_FILE) -> list[dict]:
    lines = path.read_text().splitlines()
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


# The second set is well formed too, and every question has a right answer worked out.
def test_second_set():
    tasks, first = load_tasks(TASKS_V2_FILE), load_tasks()
    gold = json.loads((TASKS_FILE.parent / "gold" / "gold_v2.json").read_text())
    assert Counter(task["category"] for task in tasks) == PLANNED_MIX_V2
    assert {task["id"] for task in tasks} == set(gold)
    for task in tasks:
        assert set(task) == set(first[0]), task["id"]
        assert task["expected"] in EXPECTED and set(task["tools"]) <= set(TOOLS), task["id"]
        assert gold[task["id"]]["must_include"] or gold[task["id"]]["picks"] is not None, task["id"]
        # A place can only be the right pick if the question names it, and the question must ask for picks.
        picks = gold[task["id"]]["picks"]
        assert set(picks or []) <= set(task["postcodes"]), task["id"]
        assert (picks is not None) == ("in your first sentence" in task["question"]), task["id"]
        assert all(postcode in task["question"] for postcode in task["postcodes"]), task["id"]


# The new questions use only new places, so nothing learned from the old ones helps.
def test_second_set_uses_new_places():
    def places(tasks):
        return {postcode for task in tasks for postcode in task["postcodes"]}

    assert not places(load_tasks()) & places(load_tasks(TASKS_V2_FILE))
