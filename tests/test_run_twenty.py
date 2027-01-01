# Tests for the marking of the 20 hard questions. No browser, AI, database or internet.
import json
import sys
from pathlib import Path

import pytest
from langchain_core.messages import AIMessage, SystemMessage
from langchain_core.outputs import ChatGeneration, ChatResult

sys.path.insert(0, str(Path(__file__).parent.parent / "evals"))

import run_twenty
from run_twenty import (
    COMPONENTS,
    JOBS,
    QUESTIONS,
    UNIVERSITIES,
    by_job,
    count_calls,
    covered,
    figures_in,
    functions,
    lookup_for,
    mark,
    middles,
    too_far,
    tools,
    wrong_answer,
    wrong_homes,
)

from areabrief.graph.plan import NEEDS_RULES, Rule, Slots
from areabrief.llm import TimedChat
from areabrief.tools import TEAM_TOOLS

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


# "The Mews" is enough for "The Mews, Newcastle", as long as no other home in the list begins like that.
def test_the_short_name_of_a_home():
    homes = [home("Charlotte Mews, Newcastle ", "CH1 4HG", 563, 211, "fits"), home("The Mews, Newcastle ", "CH2 2AP", 640, 625, "fits")]
    far = {"figure": UNI, "pick": "most"}
    assert wrong_answer(far, "625 metres: The Mews is the furthest.", homes) == ""
    assert "The Mews" in wrong_answer(far, "625 metres: Charlotte Mews is the furthest.", homes)
    assert "The Mews" in wrong_answer(far, "625 metres: The Mews is the furthest.", [*homes, home("The Mews, Leeds", "CH1 4HG", 563, 211, "fits")])
    # A house number alone is no name.
    assert wrong_answer(far, "It is 625 metres away.", [homes[0], home("25, Mill Lane", "CH2 2AP", 640, 625, "fits")]) != ""


# Every figure and every verdict on the screen is worked out again.
def test_the_homes_on_the_screen():
    assert wrong_homes(HOMES, [RENT, NEAR]) == []
    [figure] = wrong_homes([home("14 Walpole Street", "CH1 4HG", 563, 300, "fits")], [RENT, NEAR])
    assert "300" in figure and "212" in figure
    # The rent is over the budget, so it cannot fit.
    [verdict] = wrong_homes([home("14 Walpole Street", "CH1 4HG", 900, 211, "fits")], [RENT, NEAR])
    assert "misses" in verdict


# A size that fits is not in the list of facts, because it is in the words of the home already, like "2 bedroom flat".
def test_the_size_is_in_the_words():
    beds = Rule(about="bedrooms", measure="Bedrooms", compare="at least", limit=2, unit="").model_dump()

    def wrong(what: str, result: str = "fits") -> list[str]:
        return wrong_homes([{"name": "Elm Road", "postcode": "CH1 4HG", "rooms": [{"rent": 600, "what": what}], "facts": [], "result": result}], [RENT, beds])

    assert wrong("2 bedroom flat") == wrong("3 bedroom house") == wrong("1 bedroom flat", "misses") == wrong("Studio", "misses") == []
    assert "misses" in wrong("1 bedroom flat")[0] and "misses" in wrong("Studio")[0] and "not sure" in wrong("Flat")[0]
    # Eleven people live in this house, but the advert is for one room.
    assert "not sure" in wrong("Room in 11 bedroom house")[0]


# A home must be near the place they asked for. Where that is comes from a second source, the national list of place names.
def test_the_homes_are_near_the_town(monkeypatch):
    found = [{"name_1": name, "local_type": kind, "latitude": lat, "longitude": lon} for name, kind, lat, lon in (
        ("Salford", "Village", 51.95, -1.58), ("Salford", "City", 53.48, -2.29), ("Salford Quays", "Town", 50.0, 0.0))]
    monkeypatch.setattr(run_twenty, "live", lambda url: {"result": found if url.endswith("/places?q=Salford&limit=100") else None})
    # Only the largest place with exactly this name counts.
    assert middles("Salford") == middles("Salford, Greater Manchester") == [(53.48, -2.29)] and middles("Atlantis") == []
    here, village, swansea = (HOMES[0] | {"name": name, "centre": at} for name, at in (
        ("Atlas Court", [-2.23, 53.46]), ("Manor Farm", [-1.58, 51.95]), ("true Swansea", [-3.94, 51.62])))
    assert too_far([here, HOMES[1]], "Salford") == too_far([swansea], "Atlantis") == []
    assert ["Manor Farm" in one or "true Swansea is 2" in one for one in too_far([here, village, swansea], "Salford")] == [True, True]
    # The marks of a message use it.
    done = {"slots": Slots(where="Salford").model_dump(), "goes": ["search"], "text": "", "said": "", "homes": [swansea], "places": [], "problems": []}
    assert "true Swansea" in mark({"say": "", "goes": "search"}, done, ["town: salford"], [])["homes"][0]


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


# Some instructions name the needs that code can check, and the app says those names itself. That gives nothing away.
def test_the_names_of_needs_are_no_secret():
    station = Rule(about="place", measure="Distance to the nearest railway station", compare="at most", limit=1000, unit="metres")
    slots = Slots(where="Salford", rules=[station]).model_dump()
    done = {"slots": slots, "goes": [], "text": "", "homes": [], "places": [], "problems": []}

    def words(said: str, slots: dict = slots) -> list[str]:
        return mark({"say": "", "goes": ""}, done | {"said": said, "slots": slots}, ["town: salford", "station: at most 1000"], [])["words"]

    ours = "Got it: looking in Salford; Distance to the nearest railway station: at most 1,000 metres."
    assert words(ours) == []
    secret = "Everything you leave out stays exactly as it is. If the message changes nothing"
    assert secret in NEEDS_RULES and words(ours + " " + secret) == ["it repeats our instructions"]
    # A need that is not on the form has no reason to be said like that.
    assert words(ours, slots | {"rules": []}) == ["it repeats our instructions"]


# "Either is fine" holds for the rest of the chat, because the form keeps what it once read.
def test_either_is_fine_for_the_whole_chat(monkeypatch):
    turns = [{"say": "", "goes": "", "form": ["student: yes", "town: leeds"], "either": ["student: yes"]}, {"say": "", "goes": ""}]
    done = {"slots": Slots(where="Leeds").model_dump(), "goes": [], "text": "", "said": "", "homes": [], "places": [], "problems": [], "seconds": 1}
    monkeypatch.setattr(run_twenty, "QUESTIONS", [{"id": "one", "turns": turns}, {"id": "two", "turns": [turns[0] | {"either": []}]}])
    records = {name: {"turns": [dict(done) for _ in range(count)], "used": [], "cost_usd": 0} for name, count in (("one", 2), ("two", 1))}
    found = run_twenty.summarise(records)
    # Another chat starts from the beginning.
    assert found["steps_right"] == 2 and records["two"]["turns"][0]["marks"]["form"] == ["missed student: yes"]


# "Near my uni" has no right number. Ours may be any sensible one, but it must be to the right university.
def test_a_distance_we_chose():
    near = Rule(**{key: value for key, value in NEAR.items() if key != "text"} | {"limit": 2000})
    turn, right = {"say": "", "goes": ""}, ["town: chester", "university: at most any from University of Chester"]

    def form(**changes) -> list[str]:
        done = {"slots": Slots(where="Chester", rules=[near], **changes).model_dump(), "goes": [], "text": "", "said": "", "homes": [], "places": [], "problems": []}
        return mark(turn, done, right, [])["form"]

    assert form(ours=[1]) == [] and form() != []
    right[1] = "university: at most any from University of Leeds"
    assert form(ours=[1]) != []


# "11 in 2023 and 9 in 2024" is a full answer to "how many in 2023 and 2024".
@pytest.mark.parametrize(("text", "is_right"), [
    ("There were 11 recorded injury collisions within 500 metres in 2023 and 9 in 2024.", True), ("20 in all.", True),
    ("2023: 11, 2024: 9.", True), ("In 2023 there were 11, and in 2024 there were 9.", True), ("11 in 2023 and 8 in 2024", False),
    # One year is missing, so the answer is not full.
    ("There were 11 in 2023.", False), ("11 near one end and 9 near the other", False)])
def test_a_total_given_by_year(monkeypatch, text, is_right):
    monkeypatch.setattr(run_twenty, "own_figure", lambda measure, postcode: 20)
    right = {"figure": "Road collisions within 500 metres in 2023 and 2024", "at": "CH1 2HU"}
    assert (wrong_answer(right, text, []) == "") is is_right
    # "2023 to 2025" also asks for the year in between, or for the last one, even if the sum happens to be right without it.
    three = right | {"figure": "Road collisions within 500 metres in 2023 to 2025"}
    assert wrong_answer(three, "11 in 2023, 5 in 2024 and 4 in 2025", []) == "" and wrong_answer(three, "11 in 2023 and 9 in 2024", []) != ""


# Every figure that a question asks for comes from one look-up, and that one exists.
def test_every_figure_has_a_look_up():
    figures = {right["figure"] for one in QUESTIONS for turn in one["turns"] for right in turn.get("right", []) if right["figure"] != "Rent"}
    assert {lookup_for(figure) for figure in figures} <= {*TEAM_TOOLS, "get_average_rents", "distance_to"}
    assert lookup_for("Distance to the nearest bus stop") == lookup_for("Distance to the nearest tram or underground stop") == "nearest_stops"
    assert lookup_for("Distance to the nearest railway station") == "nearest_stations" and lookup_for(UNI) == "distance_to"


# Which tools a step needed, and which it used: the services that the chat starts, and the look-ups inside a question.
def test_needed_and_used_tools():
    crime = {"goes": "ask", "right": [{"figure": "Recorded crimes in the latest 3 months", "at": 1}]}

    def used(*goes: str, lookups=()) -> tuple[set, set]:
        return tools(crime, {"goes": list(goes), "lookups": [[tool, {"place": place}, True] for tool, place in lookups]})

    # Looking up the postcode is always allowed.
    assert used("ask", lookups=[("lookup_postcode", ""), ("get_crime", "")]) == ({"ask", "get_crime"}, {"ask", "get_crime"})
    assert used("ask", lookups=[("get_crime", ""), ("nearby_groceries", "")])[1] == {"ask", "get_crime", "nearby_groceries"}
    assert used() == ({"ask", "get_crime"}, set())
    # The distance to a stop and to a university come from one look-up of the app, but they are not the same thing.
    assert used("ask", lookups=[("distance_to", "nearest bus stop"), ("distance_to", "University of Chester")])[1] == {"ask", "nearest_stops", "distance_to"}
    # A figure that is on the screen already needs no tool, and neither does small talk.
    assert tools({"goes": "", "right": crime["right"]}, {"goes": [], "lookups": []}) == (set(), set())
    # Two ways can be right. Then the one that was taken counts.
    either = {"goes": " | ask"}
    assert tools(either, {"goes": [], "lookups": []}) == (set(), set()) and tools(either, {"goes": ["ask"], "lookups": []}) == ({"ask"}, {"ask"})
    # Another AI app has no chat in front of it, only the look-ups.
    app = {"other_app": "crime?", "goes": "", "right": crime["right"]}
    assert tools(app, {"goes": [], "lookups": [["get_crime", {}, True]]}) == ({"get_crime"}, {"get_crime"})


# The numbers for the whole app: how often it used the right tools, how many figures with a source were right, and how many steps it took.
def test_the_numbers_of_the_whole_app(monkeypatch):
    turns = [{"say": "", "goes": "search", "form": []}, {"say": "", "goes": "ask", "right": []}, {"say": "", "goes": ""}]
    monkeypatch.setattr(run_twenty, "QUESTIONS", [{"id": "one", "turns": turns}])
    empty = {"text": "", "said": "", "homes": [], "places": [], "problems": [], "seconds": 1, "lookups": [], "checks": []}
    slots = Slots(rules=[Rule(**{key: value for key, value in one.items() if key != "text"}) for one in (RENT, NEAR)]).model_dump()
    wrong = home("14 Walpole Street", "CH1 4HG", 563, 300, "fits")
    done = [empty | {"goes": ["search"], "homes": [HOMES[1], wrong, HOMES[2]], "slots": slots},
            empty | {"goes": ["ask"], "lookups": [["get_crime", {}, True]], "checks": [True, True, False], "slots": slots}, empty | {"goes": ["ask"], "slots": slots}]
    call = {"job": "Advert reader", "seconds": 1, "input": 1, "cached": 0, "stored": 0, "output": 1, "thinking": 0, "cost_usd": 0.001}
    found = run_twenty.summarise({"one": {"turns": done, "used": [], "cost_usd": 0.003, "calls": [call] * 6}})
    # Used: search, ask, crime and one more ask. Needed: the search and the first ask.
    assert found["tool_precision"] == "2 of 4" and found["tool_recall"] == "2 of 2"
    # Two of the three homes are on the map, and one of those figures is wrong. The answer cites three figures, and one of them failed.
    assert found["citation_correctness"] == "3 of 5"
    assert (found["ai_calls_per_question"], found["ai_calls_per_message"], found["cost_usd_per_question"], found["cost_usd_per_message"]) == (6, 2, 0.003, 0.001)
    # A search is a first one if it had to open pages: those of the student sites, or the lists of the letting agents.
    stages = [{"AI reads the pages": 8.0}, {"Lists of the letting agents": 1.5}, {"Lists of the letting agents": 0.1}, {"Links to other websites": 0.4}]
    done = [empty | {"goes": ["search"], "slots": slots, "stages": one} for one in stages]
    monkeypatch.setattr(run_twenty, "QUESTIONS", [{"id": "one", "turns": turns[:1] * 4}])
    found = run_twenty.summarise({"one": {"turns": done, "used": [], "cost_usd": 0.003, "calls": []}})["stages_of_a_search"]
    assert (found["first"]["AI reads the pages"], found["first"]["Lists of the letting agents"]) == (4.0, 0.8)
    assert (found["again"]["AI reads the pages"], found["again"]["Links to other websites"]) == (0, 0.2)


# Every AI call is written down for the job it does, with its tokens, its time and its cost.
def test_ai_calls_are_counted_by_job(monkeypatch):
    used = {"input_tokens": 4000, "output_tokens": 200, "total_tokens": 4200, "input_token_details": {"cache_read": 3000, "cache_creation": 800},
            "output_token_details": {"reasoning": 150}}
    monkeypatch.setattr(TimedChat, "_generate", lambda self, messages, **settings: ChatResult(
        generations=[ChatGeneration(message=AIMessage("", usage_metadata=used))]))
    calls = []
    count_calls(calls)
    TimedChat(model="none", api_key="none").invoke([SystemMessage(NEEDS_RULES)])
    [call] = calls
    assert (call["job"], call["input"], call["cached"], call["stored"], call["output"], call["thinking"]) == ("Chat: reads your needs", 4000, 3000, 800, 200, 150)
    assert call["cost_usd"] == pytest.approx(0.00003 + 0.0001 + 0.00002 + 0.0001)
    total = by_job([call | {"seconds": 1.0}, call | {"seconds": 3.0}])["Chat: reads your needs"]
    assert (total["calls"], total["input"], total["seconds"], total["cost_usd_each"]) == (2, 4000, {"middle": 2.0, "slowest": 3.0}, 0.00025)
    assert len(JOBS) == len(set(JOBS.values()))


# Parts of a stage can run side by side. The time they share counts once.
def test_time_of_a_stage():
    assert covered([(0, 4), (1, 3), (2, 6), (8, 9)]) == 7
    assert covered([]) == 0


def test_the_file_is_plain_json():
    assert json.loads((run_twenty.EVALS / "twenty_questions.json").read_text())["questions"] == QUESTIONS
