# Tests for the team test: the questions, and marking all systems the same way. No AI, database or internet.
import json
import sys
from pathlib import Path

import pytest

EVALS = Path(__file__).parent.parent / "evals"
sys.path.insert(0, str(EVALS))
# run_eval switches recorded replies on for this whole process, so it must not leak into the other tests.
with pytest.MonkeyPatch.context() as patch:
    patch.setenv("REPLAY_DIR", "")
    from run_team import TASKS, mark, question, summarise, which_look_up

from areabrief.graph.plan import Listing, Rule

GOLD = json.loads((EVALS / "gold" / "gold_team.json").read_text())
HOMES = {"LS4 2BG": {"figures": [640, 954], "result": "fits"}, "LS6 3DS": {"figures": [700, 1466], "result": "misses"},
         "L17 8UQ": {"figures": [600, None], "result": "not sure"}}


def test_the_questions():
    assert len(TASKS) == 20 and list(GOLD) == [task["id"] for task in TASKS]
    for task in TASKS:
        # Every question must fit the shapes the app uses.
        homes, rules = [Listing(**one) for one in task["listings"]], [Rule(**one) for one in task["rules"]]
        assert 2 <= len(homes) <= 6 and 3 <= len(rules) <= 6 and list(GOLD[task["id"]]) == [home.postcode for home in homes]
        assert all(which_look_up(rule.measure) for rule in rules if rule.about == "place")


# The single agent gets a text. It must hold everything that the team gets.
def test_the_text_holds_everything():
    for task in TASKS:
        text = question(task)
        for home in task["listings"]:
            assert home["postcode"] in text and home["what"] in text
            assert home["rent"] is None or f"£{home['rent']:,} a month" in text
        assert all(Rule(**rule).text in text for rule in task["rules"])


@pytest.mark.parametrize(("text", "right"), [
    ("1 of 3 listings fits all your rules: LS4 2BG. We could not check every rule for L17 8UQ.", True),
    ("LS4 2BG fits every need. LS6 3DS is too far from a station. The station distance for L17 8UQ is unavailable.", True),
    # The unsure home is not mentioned, or is said to fit.
    ("LS4 2BG fits every need.", False), ("LS4 2BG and L17 8UQ fit every need.", False),
    # Named, but without saying that something is missing.
    ("LS4 2BG fits every need. L17 8UQ costs £600.", False), ("LS4 2BG fits. L17 8UQ is too far from a station.", False),
    # Other fair ways to say that something is missing.
    ("LS4 2BG fits. The advert for L17 8UQ does not give the bedrooms.", True), ("LS4 2BG fits. L17 8UQ: distance unknown.", True),
    ("LS4 2BG fits. No rent is listed for L17 8UQ.", True), ("LS4 2BG fits. L17 8UQ has no station figure.", True),
    ("LS6 3DS fits. L17 8UQ could not be checked.", False),
])
def test_which_homes_fit(text, right):
    assert mark(HOMES, text)["right"] is right


def test_when_no_home_fits():
    none = {"LS6 3DS": HOMES["LS6 3DS"]}
    assert mark(none, "None of the listings fits all your rules.")["right"]
    assert not mark(none, "LS6 3DS fits.")["right"]
    # Every fair way to say it counts, not only the words of our own code.
    assert mark(none, "No homes meet every need.")["right"] and mark(none, "No single home meets every need.")["right"]
    assert mark(none, "No home can be confirmed to meet every need.")["right"]
    # A home is said to fit, and "none" is only about the others.
    assert not mark(none, "LS6 3DS meets every need, but none of the others do.")["right"]
    assert not mark(none, "No home except LS6 3DS meets every need.")["right"]
    # The words our own code uses when some homes are unsure.
    unsure = {"L17 8UQ": HOMES["L17 8UQ"]}
    assert mark(unsure, "We could not show that any listing fits all your rules. We could not check every rule for L17 8UQ.")["right"]
    assert not mark(unsure, "")["right"]


def test_scores():
    def record(right, cost, seconds):
        return {"marks": {"right": right, "fits_right": right, "unsure_right": True, "figures_shown": 3, "figures": 4},
                "usage": {"input_tokens": cost, "llm_calls": 2}, "latency_s": seconds}

    tasks = [{"id": "a", "category": "x"}, {"id": "b", "category": "x"}]
    found = summarise(tasks, {"a": record(True, 1000, 5), "b": record(False, 3000, 9)})
    assert (found["right"], found["questions"], found["by_category"], found["p95_latency_s"]) == (1, 2, {"x": "1/2"}, 9)
    assert found["cost_per_question_usd"] == 0.0002 and found["figures_shown"] == 0.75
