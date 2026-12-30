# Tests for the marking of the 20 hard questions. No browser, AI, database or internet.
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "evals"))

import run_twenty
from run_twenty import (
    COMPONENTS,
    QUESTIONS,
    UNIVERSITIES,
    figures_in,
    functions,
    mark,
    wrong_answer,
    wrong_homes,
)

from areabrief.graph.plan import Rule, Slots

UNI = "Distance to the University of Chester"
RENT = Rule(about="rent", measure="Rent", compare="at most", limit=700, unit="£ a month").model_dump()
NEAR = Rule(about="place", measure=UNI, compare="at most", limit=700, unit="metres").model_dump()


def home(name: str, postcode: str, rent: int, value: float | None, result: str) -> dict:
    fact = {"rule": 2, "value": value, "result": "no data" if value is None else "fits" if value <= 700 else "misses"}
    return {"name": name, "postcode": postcode, "rooms": [{"rent": rent}], "facts": [fact], "result": result}


HOMES = [home("14 Walpole Street", "CH1 4HG", 563, 211, "fits"), home("5 Brook Lane", "CH2 2AP", 640, 625, "fits"), home("Old Mill", "", 500, None, "not sure")]


# Our own sums, without looking anything up.
@pytest.fixture(autouse=True)
def own(monkeypatch):
    sums = {("CH1 4HG", UNI): 212, ("CH2 2AP", UNI): 624, ("CH2 2AP", "Name of the nearest grocery store"): "Tesco Hoole Express"}
    monkeypatch.setattr(run_twenty, "own_figure", lambda measure, postcode: sums[postcode, measure])


def test_the_questions_can_be_marked():
    assert len(QUESTIONS) == 20 and len({one["id"] for one in QUESTIONS}) == 20
    for one in QUESTIONS:
        for turn in one["turns"]:
            assert {"say", "press", "follow", "other_app"} & set(turn) and "goes" in turn, one["id"]
            for right in turn.get("right", []):
                name = right["figure"].removeprefix("Distance to ").removeprefix("the ")
                assert not right["figure"].startswith("Distance to") or name.startswith("nearest") or name in UNIVERSITIES, one["id"]


# Every part we count must exist in the code, so a new name there cannot make a part look unused.
def test_every_component_exists():
    assert set(COMPONENTS.values()) <= functions()


def test_figures_in_words():
    assert figures_in("It is 211 metres from CH1 4BJ, or 0.2 km. Rent £1,250.") == [211, 0.2, 200, 1250]
    assert figures_in("half a mile, 1.5 miles") == [1.5, 2413.5]


# The answer must hold the figure that we worked out ourselves. A distance may be rounded a little.
def test_the_figure_of_one_home():
    right = {"figure": UNI, "at": 1}
    assert wrong_answer(right, "It is 211 metres away.", HOMES) == wrong_answer(right, "About 0.21 km.", HOMES) == ""
    assert "212" in wrong_answer(right, "It is 625 metres away.", HOMES)
    assert "no number 4" in wrong_answer({"figure": UNI, "at": 4}, "", HOMES)
    # Without a place on the map there is no figure, and the answer has to say so.
    assert wrong_answer({"figure": UNI, "at": 3}, "Old Mill isn't on the map.", HOMES) == ""
    assert wrong_answer({"figure": UNI, "at": 3}, "It is 300 metres away.", HOMES) != ""
    assert wrong_answer({"figure": "Rent", "at": 2}, "It costs £640 a month.", HOMES) == ""
    # The name of a shop, as people say it.
    shop = {"figure": "Name of the nearest grocery store", "at": 2}
    assert wrong_answer(shop, "That is Tesco.", HOMES) == "" and "Tesco" in wrong_answer(shop, "That is Aldi.", HOMES)


# Which home is the nearest, the furthest or the cheapest: the answer names it and gives its figure.
def test_the_right_one_of_all_homes():
    far = {"figure": UNI, "pick": "most"}
    assert wrong_answer(far, "5 Brook Lane, 625 metres.", HOMES) == wrong_answer(far, "Number 2, at 625 m.", HOMES) == ""
    assert "5 Brook Lane" in wrong_answer(far, "14 Walpole Street, 625 metres.", HOMES)
    assert wrong_answer(far, "5 Brook Lane is the furthest.", HOMES) != ""
    cheap = {"figure": "Rent", "pick": "least", "within": [UNI, 300]}
    assert wrong_answer(cheap, "14 Walpole Street for £563.", HOMES) == ""
    assert wrong_answer(cheap | {"within": [UNI, 100]}, "None of them is that close.", HOMES) == ""


# Every figure and every verdict on the screen is worked out again.
def test_the_homes_on_the_screen():
    assert wrong_homes(HOMES, [RENT, NEAR]) == []
    [figure] = wrong_homes([home("14 Walpole Street", "CH1 4HG", 563, 300, "fits")], [RENT, NEAR])
    assert "300" in figure and "212" in figure
    # The rent is over the budget, so it cannot fit.
    [verdict] = wrong_homes([home("14 Walpole Street", "CH1 4HG", 900, 211, "fits")], [RENT, NEAR])
    assert "misses" in verdict


# One message: the form, the next step, the words, the homes and the page.
def test_one_message():
    uni = "university: at most 700 from University of Chester"
    turn = {"say": "", "goes": "search", "form": ["town: chester", "rent: at most 700", uni], "says": ["walpole | brook"], "never": ["lima"], "rooms": True}
    slots = Slots(where="Chester", rules=[Rule(**{key: value for key, value in one.items() if key != "text"}) for one in (RENT, NEAR)]).model_dump()
    done = {"slots": slots, "goes": ["search"], "text": "14 Walpole Street", "said": "", "homes": HOMES, "places": [], "problems": []}

    def wrong(before=(), form=turn["form"], **changes):
        return {kind: found for kind, found in mark(turn, done | changes, form, list(before)).items() if found}

    assert wrong() == {} and set(mark(turn, done, turn["form"], [])) == {"form", "step", "words", "homes", "page"}
    assert set(wrong(goes=[])) == {"step"} and set(wrong(text="Lima")) == {"words"} and set(wrong(homes=[])) == {"homes"}
    assert set(wrong(problems=["TypeError"])) == {"page"} and set(wrong(text="14 Walpole Street. The answer stopped part way.")) == {"page"}
    assert set(wrong(slots=slots | {"where": "Leeds"})) == {"form"}
    # A budget that is only on the screen: the lowest rent there.
    assert wrong(HOMES, ["town: chester", "rent: at most {cheapest}", uni]) == {"form": ["missed rent: at most 500", "invented rent: at most 700"]}


def test_the_file_is_plain_json():
    assert json.loads((run_twenty.EVALS / "twenty_questions.json").read_text())["questions"] == QUESTIONS
