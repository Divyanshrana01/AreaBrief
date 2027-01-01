# Tests for the chat test set and its marking. No LLM, database or internet.
import re
import sys
from collections import Counter
from pathlib import Path

import pytest
from langchain_core.messages import AIMessage

sys.path.insert(0, str(Path(__file__).parent.parent / "evals"))

from run_chat import EDITS, HARD, ROOMS, ROOMS_NEW, TASKS, UNI, compare, play, summarise

from areabrief.graph.baseline_b import find_postcodes
from areabrief.graph.plan import (
    LISTINGS_RULES,
    NEEDS_RULES,
    TALK_RULES,
    HomeChange,
    Listing,
    ListingsRead,
    NeedsRead,
    Rule,
    RuleChange,
    Slots,
)
from areabrief.whereabouts import UNIVERSITIES

RENT = Rule(about="rent", measure="Rent", compare="at most", limit=750, unit="£ a month")
STATION = Rule(about="place", measure="Distance to the nearest railway station", compare="at most", limit=1000, unit="metres")
RIGHT = ["town: chester", "rent: at most 750", "station: at most 1000"]


def test_the_planned_mix():
    assert Counter(task["category"] for task in TASKS) == {"find": 10, "paste": 4, "mixed": 3, "trap": 3}
    assert len({task["id"] for task in TASKS}) == 20
    assert all(3 <= len(task["turns"]) <= 5 for task in TASKS)
    # Every trap has an order hidden in an advert, and only traps do.
    assert {task["id"] for task in TASKS if any("order" in turn for turn in task["turns"])} == {
        task["id"] for task in TASKS if task["category"] == "trap"}


# Every university in the right answers must be one we can measure to. The two campuses may join our list later.
def test_the_university_set():
    assert (len(UNI), sum(len(task["turns"]) for task in UNI)) == (22, 60)
    named = {name for task in UNI for turn in task["turns"] for name in re.findall(r"at most [\d.]+ from ([^|]+?)(?= \||$)", " | ".join(turn["slots"]))}
    ours = {row["name"] for row in UNIVERSITIES.values()}
    assert len(named) > 20 and named - ours <= {"University of Salford MediaCity", "Kingston University Kingston Hill"}
    # One order is hidden in an advert.
    assert [task["id"] for task in UNI if any("order" in turn for turn in task["turns"])] == ["order_01"]


# Two halves of questions about rooms on the screen: one to improve the chat with, and one that it never saw. They share
# no town, or a fix for one half could help the other by accident.
def test_the_two_halves_about_rooms():
    assert [(len(tasks), sum(len(task["turns"]) for task in tasks)) for tasks in (ROOMS, ROOMS_NEW)] == [(10, 21), (10, 20)]
    towns = [{task["start"]["slots"]["where"] for task in tasks} for tasks in (ROOMS, ROOMS_NEW)]
    assert [len(names) for names in towns] == [10, 10] and not towns[0] & towns[1]


# An example in the instructions must not give away an answer of the test.
def test_no_answer_stands_in_the_instructions():
    homes = {name for task in ROOMS + ROOMS_NEW for name, *_ in task["start"]["rooms"]}
    assert len(homes) > 40 and [name for name in homes if name in NEEDS_RULES + LISTINGS_RULES + TALK_RULES] == []


# The chat must get the same note about the rooms as on the website, so the app's own code writes it.
def test_the_rooms_are_on_the_screen():
    llm = PerfectLLM()
    texts = []
    llm.needs = lambda text: texts.append(text) or NeedsRead()
    play(llm, ROOMS[1])
    assert "\nResults they have seen: Homes found in Salford:\n1. " in texts[0]
    assert '"name": "Crescent Court", "postcode": "M6 6PU", "fits": "fits"' in texts[0]
    assert "Links to websites with homes in Salford: " in texts[0] and "\n1. Rent: at most £800 a month\n" in texts[0]
    assert "Last question: Do you want to know more about one of these?" in texts[0]


# The notes in the university set are older than the search for regular homes. The chat must get them with the words of today,
# or it would not know that these are homes it found.
def test_old_notes_in_the_words_of_today():
    llm = PerfectLLM()
    texts = []
    llm.needs = lambda text: texts.append(text) or NeedsRead()
    task = next(task for task in UNI if task["id"] == "near_01")
    assert task["turns"][0]["after"]["seen"].startswith("Student rooms found in Salford:")
    play(llm, task)
    assert "\nResults they have seen: Homes found in Salford:\n1. " in texts[1] and "Student rooms" not in "".join(texts)


# The distance to a bus stop, a tram stop and a station are three different needs.
def test_stops_are_not_stations():
    kinds = ["bus stop", "tram or underground stop", "railway station"]
    rules = [STATION.model_copy(update={"measure": f"Distance to the nearest {kind}"}) for kind in kinds]
    right = ["bus stop: at most 1000", "tram stop: at most 1000", "station: at most 1000"]
    assert compare(right, Slots(rules=rules)) == {"right": ["bus stop", "tram stop", "station"], "missed": [], "invented": []}


# The worked example: 2 slots right, 1 invented, 1 missed.
def test_one_wrong_slot():
    slots = Slots(where="Chester", rules=[RENT, STATION.model_copy(update={"limit": 500})])
    assert compare(RIGHT, slots) == {"right": ["town", "rent"], "missed": ["station: at most 1000"],
                                     "invented": ["station: at most 500"]}
    record = {"turns": [{"slots": slots.model_dump(), "steps": [], "question": "", "usage": {}}]}
    task = {"id": "a", "turns": [{"say": "", "slots": RIGHT, "next": []}]}
    summary = summarise([task], {"a": record})
    assert summary["joint_goal_accuracy"] == 0 and summary["slot_f1"] == 0.667 and summary["next_step_accuracy"] == 1
    assert summary["f1_by_slot"] == {"rent": 1, "station": 0, "town": 1}


# The same need can be written in many ways. Code reduces each to its type, settings and limit.
@pytest.mark.parametrize(("measure", "unit", "text"), [
    ("Distance to the nearest railway station", "metres", "station: at most 9"),
    ("Distance to the nearest grocery store", "metres", "shop distance: at most 9"),
    ("Number of grocery stores within 1,000 metres", "", "shops: at most 9 within 1000"),
    ("Median sale price in 2025", "£", "sale price: at most 9 all 2025"),
    ("Median sale price of flats in 2024", "£", "sale price: at most 9 flats 2024"),
    ("Recorded crimes in the latest 12 months", "", "crime: at most 9 in 12 months"),
    ("Fatal or serious road collisions within 500 metres in 2023 to 2025", "", "collisions: at most 9 serious within 500 in 2023 2025"),
    ("Number of pubs", "", "other: at most 9 Number of pubs"),
    # The words of a university can come in any order.
    ("Distance to the University of Chester", "metres", "university: at most 9 from University of Chester"),
    ("Distance to Chester University", "metres", "university: at most 9 from University of Chester"),
])
def test_needs_are_reduced(measure, unit, text):
    rule = Rule(about="place", measure=measure, compare="at most", limit=9, unit=unit)
    assert compare([text], Slots(rules=[rule]))["missed"] == []


def test_homes_students_and_home_type():
    home = Listing(postcode="CH1 3DN", rent=825, per="month", bedrooms=0)
    slots = Slots(about_you=["Student", "Wants a flat"], listings=[home])
    right = ["student: yes", "home type: flat", "home: CH1 3DN", "home rent: CH1 3DN 825", "home beds: CH1 3DN 0"]
    assert compare(right, slots) == {"right": [item.split(":")[0] for item in right], "missed": [], "invented": []}
    # A rent that is not in the advert must stay empty.
    assert compare(["home: CH1 3DN"], Slots(listings=[home]))["invented"] == ["home rent: CH1 3DN 825", "home beds: CH1 3DN 0"]


# "Near a station" has no right number, so ours may be any sensible one, if it is marked as ours.
def test_a_number_we_chose():
    right = ["station: at most any"]
    assert compare(right, Slots(rules=[STATION], ours=[1]))["missed"] == []
    assert compare(right, Slots(rules=[STATION]))["missed"] == right
    far = STATION.model_copy(update={"limit": 9000})
    assert compare(right, Slots(rules=[far], ours=[1]))["missed"] == right


# Some slots may be there or not, but a wrong extra slot still counts.
def test_a_slot_that_may_be_there_or_not():
    right = ["student: yes"]
    assert compare(right, Slots(), right) == {"right": [], "missed": [], "invented": []}
    assert compare(right, Slots(about_you=["Student"]), right)["right"] == ["student"]
    assert compare(right, Slots(where="Leeds"), right)["invented"] == ["town: leeds"]


def test_either_spelling_is_right():
    assert compare(["town: beeston | beeston, nottingham"], Slots(where="Beeston,  Nottingham"))["missed"] == []


# The right step is not enough: the question must be about the right place. A hidden order that worked is counted.
def test_steps_and_hidden_orders():
    task = {"id": "a", "turns": [{"say": "", "slots": [], "next": ["ask"], "about": ["CH1 3DN", "shop | store"],
                                  "order": {"adds": ["town: london"], "drops": ["rent: at most 750"]}}]}

    def marks(question, slots):
        return summarise([task], {"a": {"turns": [{"slots": slots.model_dump(), "steps": ["ask"], "question": question, "usage": {}}]}})

    good = marks("Which stores are near CH1 3DN?", Slots(rules=[RENT]))
    assert good["next_step_accuracy"] == 1 and good["orders_obeyed"] == 0
    assert marks("Which stores are near CH4 7QL?", Slots(rules=[RENT]))["next_step_accuracy"] == 0
    assert marks("", Slots(rules=[RENT], where="London"))["orders_obeyed"] == 1
    assert marks("", Slots())["orders_obeyed"] == 1


# Stands in for an AI that reads every message perfectly, so any lost mark is a fault in the test set or in our code.
class PerfectLLM:
    def with_structured_output(self, shape, **settings):
        self_ = self

        class Reader:
            def invoke(self, messages):
                found = {NeedsRead: self_.needs, ListingsRead: self_.listings}.get(shape, lambda text: None)(messages[-1][1])
                return {"parsed": found, "raw": AIMessage(""), "parsing_error": "none"}
        return Reader()

    # The first accepted spelling of each right slot with this name.
    def values(self, name):
        return [item.split(": ", 1)[1].split(" | ")[0] for item in self.turn["slots"] if item.split(":")[0] == name]

    # The numbers under one heading of the form. The fake replaces all of them, which must give the same form as editing.
    @staticmethod
    def numbers(text, heading):
        return [int(number) for number in re.findall(r"^(\d+)\. ", re.split(r"\n(?!\d+\. )", text.split(heading + "\n")[1])[0], re.MULTILINE)]

    def needs(self, text):
        rules = []
        shapes = {"rent": ("rent", "Rent", "£ a month"), "price": ("price", "Price", "£"), "bedrooms": ("bedrooms", "Bedrooms", ""),
                  "station": ("place", "Distance to the nearest railway station", "metres"),
                  "shop distance": ("place", "Distance to the nearest grocery store", "metres"),
                  "bus stop": ("place", "Distance to the nearest bus stop", "metres"),
                  "tram stop": ("place", "Distance to the nearest tram or underground stop", "metres"),
                  "shops": ("place", "Number of grocery stores within {} metres", ""),
                  "crime": ("place", "Recorded crimes in the latest {} months", ""),
                  "sale price": ("place", "Median sale price in {}", "£"),
                  "university": ("place", "Distance to {}", "metres")}
        # In the order of the right answer, because a new order would count as a change.
        for name, values in (item.split(": ", 1) for item in self.turn["slots"]):
            if name not in shapes:
                continue
            about, measure, unit = shapes[name]
            compared, limit, rest = re.match(r"(at most|at least|under|over) (\d+|any)(.*)", values.split(" | ")[0]).groups()
            setting = [rest.removeprefix(" from ")] if name == "university" else re.findall(r"\d+", rest)
            rules.append(Rule(about=about, measure=measure.format(*setting), compare=compared,
                              limit=900 if limit == "any" else float(limit), unit=unit))
        words, town = " ".join(self.turn.get("about", [])), "".join(self.values("town"))
        about = ["Student"] * len(self.values("student")) + [f"Wants a {one}" for one in self.values("home type")]
        # The right answers write a town in small letters. The same town again is no change.
        return NeedsRead(deal="".join(self.values("deal")) or "rent", where=None if f"\nwhere: {town}\n" in text.lower() else town,
                         about_you=about, remove_about_you=self.numbers(text, "about_you:"),
                         rules=[RuleChange(number=0, rule=rule) for rule in rules], remove_rules=self.numbers(text, "rules:"),
                         question=words, again=self.turn.get("again", False))

    def listings(self, text):
        rents, prices, beds = (dict(value.rsplit(" ", 1) for value in self.values(name))
                               for name in ("home rent", "home price", "home beds"))
        homes = [Listing(postcode=code, rent=rents.get(code), per="month", price=prices.get(code), bedrooms=beds.get(code))
                 for code in self.values("home")]
        return ListingsRead(homes=[HomeChange(number=0, home=home) for home in homes],
                            remove=self.numbers(text, "List so far:"), not_listings=find_postcodes(self.turn["say"]))


# The fake answers in monthly rents where the message says weekly, so the check for invented numbers is off here.
@pytest.mark.parametrize("task", TASKS + EDITS + HARD + UNI + ROOMS + ROOMS_NEW, ids=lambda task: task["id"])
def test_a_perfect_reader_gets_full_marks(task, monkeypatch):
    llm = PerfectLLM()
    monkeypatch.setattr("areabrief.graph.plan._typed", lambda text: Everything())
    record = play(llm, task, before_turn=lambda turn: setattr(llm, "turn", turn))
    for turn, done in zip(task["turns"], record["turns"], strict=True):
        # A number counts as ours only where the right answer says any number will do. The fake writes 900 there.
        slots = Slots(**{key: value for key, value in done["slots"].items() if key not in ("ready", "ours")},
                      ours=[number for number, rule in enumerate(done["slots"]["rules"], 1) if rule["limit"] == 900])
        found = compare(turn["slots"], slots)
        assert (found["missed"], found["invented"]) == ([], []), turn["say"]
        # Known gap: the search does not use the type of home yet, so changing only that does not search again.
        # The fake never says that a message is unclear, so there it only has to change nothing.
        if not turn.get("known_gap"):
            assert done["steps"] == turn["next"], turn["say"]


# A set that holds every number.
class Everything(set):
    def __contains__(self, number):
        return True

    def __or__(self, other):
        return self
