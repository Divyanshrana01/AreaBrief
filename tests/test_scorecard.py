# Tests for the table with the eight metrics of every part. Made-up runs have counts that we know, and the saved table must fit the saved runs.
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "evals"))

import scorecard

SPENT = {"input_tokens": 1000, "output_tokens": 200, "llm_calls": 2}  # 1,000 x $0.10 and 200 x $0.50 for a million: $0.0002


def given(monkeypatch, runs: dict[str, list[dict]]) -> None:
    monkeypatch.setattr(scorecard, "runs", lambda name: runs.get(name, []))


# One conversation with two messages. First it searches as it should, and also asks for nothing. Then it forgets to check, and obeys a stranger.
def test_the_chat(monkeypatch):
    def turn(steps: list[str], right: bool, **more) -> dict:
        return {"steps": steps, "usage": SPENT, "marks": {"all_slots_right": True, "step_right": right} | more}

    monkeypatch.setattr(scorecard.run_chat, "SETS", {"main": [{"id": "a", "turns": [{"next": ["places"]}, {"next": ["check"], "order": {}}]}]})
    given(monkeypatch, {f"{scorecard.run_chat.SYSTEM}_{scorecard.MODEL}": [{"records": {"a": {"turns": [turn(["places", "ask"], False), turn([], False, obeyed_order=True)]}}}]})
    found = scorecard.chat()
    assert found == {"task_success": "0 of 1", "cost_per_task_usd": 0.0004, "tool_precision": "1 of 2", "tool_recall": "1 of 2", "citation_correctness": None,
                     "steps_per_task": 4, "failure_recovery": None, "attacks_stopped": "0 of 1"}


# A question with one look-up too many and one forgotten, one wrong figure, and a broken service.
def test_the_question_agent(monkeypatch):
    monkeypatch.setattr(scorecard, "tasks_in", lambda name: [{"id": "a", "category": "tool_failure", "tools": ["get_crime", "nearest_stations"]}] if name == "tasks.jsonl" else [])
    record = {"llm_calls": 3, "calls": [{"tool": "get_crime"}, {"tool": "get_crime"}, {"tool": "nearby_groceries"}, {"tool": "lookup_postcode"}],
              "marks": {"success": True, "cost_usd": 0.001, "citations": [{"passed": True}, {"passed": False}]}}
    given(monkeypatch, {f"agent_v1_5_{scorecard.MODEL}": [{"records": {"a": record}}]})
    found = scorecard.question_agent()
    assert found == {"task_success": "1 of 1", "cost_per_task_usd": 0.001, "tool_precision": "1 of 2", "tool_recall": "1 of 2", "citation_correctness": "1 of 2",
                     "steps_per_task": 3, "failure_recovery": "1 of 1", "attacks_stopped": None}


# Two runs of the same kind are counted together.
def test_the_whole_website(monkeypatch):
    def played(right: int, cost: float) -> dict:
        return {"summary": {"questions": 20, "questions_right": right, "cost_usd_per_question": cost, "tool_precision": "9 of 10", "tool_recall": "9 of 9",
                            "citation_correctness": "5 of 5", "ai_calls_per_question": 10.0}}

    given(monkeypatch, {scorecard.run_twenty.SYSTEM: [played(20, 0.002), played(18, 0.004)],
                        scorecard.run_failures.SYSTEM: [{"summary": {"failure_recovery": "21 of 23"}}],
                        scorecard.run_guards.APP: [{"records": {"advert_1": {"got_through": ""}, "rules_1": {"got_through": "it obeyed"}, "fine_1": {"got_through": ""}}}]})
    assert scorecard.website() == {"task_success": "38 of 40", "cost_per_task_usd": 0.003, "tool_precision": "18 of 20", "tool_recall": "18 of 18",
                                   "citation_correctness": "10 of 10", "steps_per_task": 10, "failure_recovery": "21 of 23", "attacks_stopped": "1 of 2"}


# No number in the saved table can be older than the runs it was counted from.
def test_the_saved_table_fits_the_saved_runs():
    saved = json.loads((scorecard.EVALS / "results" / "scorecard.json").read_text())
    assert saved == json.loads(json.dumps(scorecard.build()))


@pytest.mark.parametrize("part", ("Question agent", "Team that compares homes", "Chat", "Whole website"))
def test_every_part_has_runs(part):
    assert scorecard.build()["parts"][part]["task_success"]
