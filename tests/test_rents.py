# Tests for average rents: the words, and how the chat answers a question about them. No database is needed.
from test_plan import FULL, FakeLLM, listings, needs

from areabrief.graph import plan
from areabrief.graph.plan import Slots
from areabrief.schemas import ToolError
from areabrief.tools.postcode import PostcodeResult
from areabrief.tools.rents import RentsResult, rents_in_words

CHESTER = RentsResult(area="Cheshire West and Chester", month="November 2026", any_size=1018, one_bed=743, two_bed=939,
                      three_bed=1153, four_bed=None, year_change=2.1)


def test_rents_in_words():
    assert rents_in_words(CHESTER) == "Official average for all of Cheshire West and Chester: £1,018 a month (Office for National Statistics, November 2026)."
    assert "Chester, 1 bedroom: £743 a month" in rents_in_words(CHESTER, 1)
    # No figure for this size: give the average of all sizes, and do not name the size.
    assert "Chester: £1,018" in rents_in_words(CHESTER, 4)


# A question about average rents gets the figure straight away, and no unrelated question from the AI.
def test_the_chat_answers_with_the_average_rent(monkeypatch):
    asked = []
    monkeypatch.setattr(plan, "rents_near", lambda place, beds: asked.append((place, beds)) or "The average is £1,018.")
    turn = plan.chat(FakeLLM([needs(rents_in="CH1 3DN")], [listings(not_listings=["CH1 3DN"])]), Slots(), "average rent in CH1 3DN?")
    assert asked == [("CH1 3DN", None)] and turn.reply == "The average is £1,018." and turn.rents_in == "CH1 3DN" and turn.steps == []
    assert "look for homes" in turn.then and turn.slots == Slots()
    # The form keeps its needs, and a change in the same message still counts.
    turn = plan.chat(FakeLLM([needs(rents_in="Leeds", rents_beds=1)], [listings()]), FULL, "average for a 1 bed there?")
    assert asked[-1] == ("Leeds", 1) and turn.slots == FULL


def test_no_average_rent_is_said_plainly(monkeypatch):
    monkeypatch.setattr(plan, "lookup_postcode", lambda code: ToolError(error="no"))
    monkeypatch.setattr(plan, "find_place", lambda name: None)
    assert plan.rents_near("CH1 3DN", None) == "I have no average rent for CH1 3DN."


# Two places have two averages. Two parts of one town have one, which is said once.
def test_the_average_rents_of_two_places(monkeypatch):
    councils = {"Chester": "Cheshire West and Chester", "Hoole": "Cheshire West and Chester", "Leeds": "Leeds"}
    monkeypatch.setattr(plan, "find_place", lambda name: PostcodeResult(postcode="", easting=1, northing=1, lat=53, lon=-2, local_authority=councils[name]))
    monkeypatch.setattr(plan, "get_average_rents", lambda area: CHESTER.model_copy(update={"area": area}))
    both = plan.rents_near("Chester or Leeds", 1)
    assert both.count("£743 a month") == 2 and both.index("all of Cheshire West and Chester, 1 bedroom") < both.index("all of Leeds, 1 bedroom")
    assert plan.rents_near("Chester or Hoole", None).count("£1,018") == 1
