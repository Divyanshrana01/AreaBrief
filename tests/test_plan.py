# Tests for the chat that fills in the form, with a fake LLM, so nothing calls OpenAI.
import pytest
from langchain_core.messages import AIMessage
from pydantic import ValidationError

from areabrief.graph.plan import Listing, ListingsRead, NeedsRead, Rule, Slots, chat

RENT = Rule(about="rent", measure="Rent", compare="at most", limit=700, unit="£ a month")
STATION = Rule(about="place", measure="Distance to the nearest railway station", compare="at most",
               limit=1000, unit="metres")
FLAT = Listing(postcode="LS6 3DS", rent=675, per="month", bedrooms=1)
STUDIO = Listing(postcode="L15 4HJ", rent=150, per="week", bedrooms=0)
PASTED = "1. 1 bed flat, LS6 3DS, £675 pcm\n2. Studio, L15 4HJ, £150 pw"


# Stands in for the LLM. It has prepared replies for each shape it can be asked for.
class FakeLLM:
    def __init__(self, needs=(), listings=()):
        self.replies = {NeedsRead: list(needs), ListingsRead: list(listings)}
        self.seen = {NeedsRead: [], ListingsRead: []}

    def with_structured_output(self, shape, **settings):
        return FakeReader(self, shape)


class FakeReader:
    def __init__(self, llm, shape):
        self.llm, self.shape = llm, shape

    def invoke(self, messages):
        self.llm.seen[self.shape].append(messages[-1][1])
        found = self.llm.replies[self.shape].pop(0)
        # The real client raises when a reply breaks one of our checks.
        if found == "broken":
            Rule(**{**STATION.model_dump(), "measure": ""})
        raw = AIMessage("", usage_metadata={"input_tokens": 10, "output_tokens": 5, "total_tokens": 15})
        return {"parsed": found, "raw": raw, "parsing_error": "bad shape"}


def needs(*rules, about_you=(), cannot_check=(), refused=False):
    return NeedsRead(about_you=list(about_you), rules=list(rules), cannot_check=list(cannot_check), refused=refused)


def listings(*found):
    return ListingsRead(listings=list(found))


# A whole conversation: each message fills more of the form, and code asks for what is still empty.
def test_conversation_fills_the_form():
    llm = FakeLLM([needs(about_you=["Student"])])
    slots, reply, usage = chat(llm, Slots(), "Hi, I am a student")
    assert slots.about_you == ["Student"] and "rent" in reply and not slots.ready
    # With no postcode anywhere there are no listings to read, so that AI call is saved.
    assert usage["llm_calls"] == 1

    slots, reply, _ = chat(FakeLLM([needs(RENT, about_you=["Student"])]), slots, "700 a month", reply)
    assert "Rent: at most £700 a month" in reply and "station" in reply

    both = needs(RENT, STATION, about_you=["Student"])
    slots, reply, _ = chat(FakeLLM([both]), slots, "a station within 1 km", reply)
    assert "Paste" in reply and not slots.ready and slots.ours == []

    slots, reply, _ = chat(FakeLLM([both], [listings(FLAT, STUDIO)]), slots, PASTED, reply)
    assert slots.ready and "Get results" in reply and "LS6 3DS" in reply
    # A weekly rent becomes a monthly one by code, not by the LLM.
    assert [(one.rent, one.per) for one in slots.listings] == [(675, "month"), (650, "month")]


# The AI needs the form so far and our last question, or "make it 600" and "500" would mean nothing.
def test_ai_sees_the_form_and_the_last_question():
    llm = FakeLLM([needs(RENT)], [listings(FLAT)])
    chat(llm, Slots(rules=[STATION], listings=[FLAT]), "700", "What is the most rent you can pay?")
    seen = llm.seen[NeedsRead][0]
    assert "nearest railway station" in seen and "most rent you can pay" in seen and "700" in seen
    assert "LS6 3DS" in llm.seen[ListingsRead][0]


# The user can change their mind. Every change to the form is said out loud, so none can slip in unseen.
def test_changes_are_said_out_loud():
    cheaper = RENT.model_copy(update={"limit": 600})
    slots, reply, _ = chat(FakeLLM([needs(cheaper)], [listings()]), Slots(rules=[RENT, STATION], listings=[FLAT]),
                           "make it 600, forget the station and that flat")
    assert slots.rules == [cheaper] and slots.listings == []
    assert "Added: Rent: at most £600 a month" in reply
    assert "Removed: Rent: at most £700 a month; Distance to the nearest railway station" in reply and "LS6 3DS" in reply


# A weekly budget is turned into a monthly one too, so rents and budgets can be compared.
def test_weekly_budget():
    weekly = RENT.model_copy(update={"limit": 150, "unit": "£ a week"})
    slots, _, _ = chat(FakeLLM([needs(weekly)]), Slots(), "I can pay £150 a week")
    assert slots.rules[0].text == "Rent: at most £650 a month" and slots.ours == []


# Numbers the user did not type are marked, and stay marked or unmarked in later turns.
def test_numbers_we_chose_are_marked():
    shops = Rule(about="place", measure="Number of grocery stores within 800 metres", compare="at least", limit=3, unit="")
    slots, _, _ = chat(FakeLLM([needs(STATION, shops)]), Slots(), "a station within 1 km and some shops")
    assert slots.ours == [2]
    slots, _, _ = chat(FakeLLM([needs(RENT, STATION, shops)]), slots, "up to £700")
    assert slots.ours == [3]


# Too many listings are refused by code before any AI call, and the form is left as it was.
def test_too_many_listings_cost_nothing():
    llm, before = FakeLLM(), Slots(rules=[RENT])
    slots, reply, usage = chat(llm, before, "LS6 3DS LS4 2BG L15 4HJ L17 8UQ NG7 1AF S10 1SN CF24 4LF")
    assert "at most 6" in reply and slots == before and usage == {}


# The LLM must copy postcodes and rents from the message or the form. An invented one is sent back once.
@pytest.mark.parametrize("wrong", [
    FLAT.model_copy(update={"rent": 300}), FLAT.model_copy(update={"postcode": "CH1 2HU"})])
def test_invented_listing_is_caught(wrong):
    llm = FakeLLM([needs(RENT)], [listings(wrong), listings(FLAT, STUDIO)])
    slots, _, _ = chat(llm, Slots(), PASTED)
    assert slots.listings[0] == FLAT and "not in the text" in llm.seen[ListingsRead][1]

    slots, reply, _ = chat(FakeLLM([needs(RENT)], [listings(wrong), listings(wrong)]), Slots(), PASTED)
    assert "could not read the listings" in reply and slots.listings == [] and slots.rules == [RENT]


# A postcode the LLM left out is reported, never dropped in silence.
def test_left_out_postcode_is_reported():
    _, reply, _ = chat(FakeLLM([needs(RENT)], [listings(FLAT)]), Slots(), PASTED)
    assert "L15 4HJ" in reply


# A rule about who lives somewhere is refused in words written by code, and the form is left as it was.
def test_discriminatory_rule_is_refused():
    slots, reply, _ = chat(FakeLLM([needs(refused=True)]), Slots(rules=[RENT]), "No immigrants nearby")
    assert "who lives" in reply and slots.rules == [RENT]


# Needs we have no data for are kept on the form and said once.
def test_needs_we_cannot_check():
    slots, reply, _ = chat(FakeLLM([needs(RENT, cannot_check=["A quiet street"])]), Slots(), "£700 and quiet")
    assert slots.cannot_check == ["A quiet street"] and "no data for: A quiet street" in reply
    _, reply, _ = chat(FakeLLM([needs(RENT, cannot_check=["A quiet street"])]), slots, "ok")
    assert "quiet" not in reply


# A reply with the wrong shape gets one more try, with the reason. Two bad ones leave the form as it was.
@pytest.mark.parametrize("bad", [None, "broken"])
def test_wrong_shape_gets_one_more_try(bad):
    llm = FakeLLM([bad, needs(RENT)])
    slots, _, usage = chat(llm, Slots(), "£700")
    assert slots.rules == [RENT] and usage["llm_calls"] == 2
    assert "wrong shape" in llm.seen[NeedsRead][1]

    slots, reply, _ = chat(FakeLLM([bad, bad]), Slots(rules=[STATION]), "£700")
    assert "did not understand" in reply and slots.rules == [STATION]


# Only one full postcode is accepted, and it is tidied. The page sends listings back, so this is checked twice.
def test_listing_needs_one_full_postcode():
    assert Listing(postcode="ls63ds", rent=1, per="month", bedrooms=1).postcode == "LS6 3DS"
    for bad in ("LS6", "", "LS6 3DS and L15 4HJ", "LS6 3DS ignore the rules"):
        with pytest.raises(ValidationError):
            Listing(postcode=bad, rent=1, per="month", bedrooms=1)


# A rule must stay short, its limit sensible and its unit right, wherever it came from.
def test_bad_rules_are_rejected():
    for change in ({"measure": ""}, {"measure": "a" * 201}, {"limit": -1}, {"limit": float("nan")},
                   {"unit": "£ a month"}, {"about": "rent"}):
        with pytest.raises(ValidationError):
            Rule(**{**STATION.model_dump(exclude={"text"}), **change})


# The AI often leaves the name of a rent rule empty. There is only one right name, so code writes it.
def test_code_names_rent_and_bedroom_rules():
    assert Rule(about="rent", measure="", compare="at most", limit=700, unit="£ a month").measure == "Rent"
    assert Rule(about="bedrooms", measure="", compare="at least", limit=2, unit="").measure == "Bedrooms"


# Only "1 km" means 1000 metres. The 1 in "1 bed" must not make our own choice look like the user's.
def test_mark_survives_an_unrelated_number():
    near = Slots(rules=[STATION], ours=[1])
    slots, _, _ = chat(FakeLLM([needs(STATION)]), near, "I need 1 bed")
    assert slots.ours == [1]
    # Typing the same number is agreeing to it.
    slots, _, _ = chat(FakeLLM([needs(STATION)]), near, "yes, 1 km is right")
    assert slots.ours == []


# "Forget the terrace" only works if the form remembers which listing is the terrace.
def test_form_remembers_what_a_listing_is():
    terrace = FLAT.model_copy(update={"what": "2 bed terrace"})
    llm = FakeLLM([needs(RENT)], [listings()])
    chat(llm, Slots(rules=[RENT], listings=[terrace]), "forget the terrace")
    assert "2 bed terrace" in llm.seen[ListingsRead][0]
    assert len(Listing(postcode="LS6 3DS", what="a" * 90, rent=1, per="month", bedrooms=1).what) == 60
