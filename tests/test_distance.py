# Tests for the look-up that measures to a university or a stop. No database and no internet.
import json
from pathlib import Path

import pytest

from areabrief.fields import _label, check_fields, unproven_numbers
from areabrief.schemas import FieldBriefing, FieldFinding, ToolError
from areabrief.toollog import ToolLog
from areabrief.tools import distance
from areabrief.tools.distance import distance_to, places_in
from areabrief.tools.postcode import PostcodeResult
from areabrief.tools.stops import Stop, StopsResult

EVALS = Path(__file__).parent.parent / "evals"


@pytest.fixture(autouse=True)
def pretend_records(monkeypatch):
    def look_up(postcode):
        if postcode == "CH99 9ZZ":
            return ToolError(error="no such postcode")
        return PostcodeResult(postcode="CH1 2HU", easting=300, northing=400, lat=53.19, lon=-2.89, local_authority="Cheshire West and Chester")

    monkeypatch.setattr(distance, "lookup_postcode", look_up)
    monkeypatch.setattr(distance, "nearest_stops", lambda easting, northing, kind: StopsResult(
        kind=kind, stops=[Stop(name="Hoole Way", atco_code="1", distance_m=48)] if kind == "bus" else []))
    monkeypatch.setattr(distance, "to_university", lambda measure, easting, northing: (
        ("University of Chester, CH1 4BJ", 500, "postcodes.io") if measure == "Distance to University of Chester" else ("We do not know where Hogwarts is.",)))


def test_places_a_question_names():
    assert places_in("Is there a bus stop or a metro near CH1 2HU, and how far is the University of Chester?") == [
        "University of Chester", "nearest bus stop", "nearest tram or underground stop"]
    assert places_in("How often does the bus come, and how far is the station from CH1 2HU?") == []


def test_distances():
    found = distance_to("ch12hu", "University of Chester")
    assert (found.postcode, found.place, found.distance_m, found.source) == ("CH1 2HU", "University of Chester, CH1 4BJ", 500, "postcodes.io")
    found = distance_to("CH1 2HU", "nearest bus stop")
    assert (found.place, found.distance_m) == ("Hoole Way, the nearest bus stop", 48)


# No answer always comes with a reason, so the writer can say it.
def test_no_distance():
    assert "within 5 km of CH1 2HU" in distance_to("CH1 2HU", "nearest tram or underground stop").error
    assert distance_to("CH1 2HU", "Hogwarts").error == "We do not know where Hogwarts is."
    assert distance_to("CH99 9ZZ", "University of Chester").error == "no such postcode"


# The label under a figure is written by code, so it always says from where to where.
def test_the_label():
    log = ToolLog({"distance_to": distance_to})
    call = log.run("distance_to", {"postcode": "CH1 2HU", "place": "University of Chester"})
    assert _label(call, "distance_m", log) == ("Straight-line distance from CH1 2HU to University of Chester, CH1 4BJ", "m", set())


# An answer may name the place it was measured to. Without a label for the name, every answer about the nearest stop was held back.
def test_the_place_may_be_named():
    log = ToolLog({"distance_to": distance_to})
    log.run("distance_to", {"postcode": "CH1 2HU", "place": "nearest bus stop"})
    answer = FieldBriefing(
        question="Is there a bus stop near CH1 2HU?", postcodes=["CH1 2HU"], caveats=[],
        summary="The nearest bus stop to CH1 2HU is Hoole Way, 48 metres away in a straight line.",
        findings=[FieldFinding(claim="Nearest bus stop", value="Hoole Way, the nearest bus stop", call_id="c1", source="s", field="place"),
                  FieldFinding(claim="Distance", value=48, call_id="c1", source="s", field="distance_m")])
    checks, shown = check_fields(answer, log)
    assert [(check.passed, check.reason) for check in checks] == [(True, None), (True, None)]
    assert [(one.claim, one.value) for one in shown.findings] == [
        ("Place measured from CH1 2HU", "Hoole Way, the nearest bus stop"),
        ("Straight-line distance from CH1 2HU to Hoole Way, the nearest bus stop", 48)]
    assert unproven_numbers(answer.question, shown, checks, log) == []
    # Another name than the one we found is still turned down, and so is the note.
    for field, value in (("place", "Chester Zoo"), ("note", "Distance is straight-line, not walking or travel distance.")):
        wrong = answer.model_copy(update={"findings": [answer.findings[0].model_copy(update={"field": field, "value": value})]})
        assert [check.passed for check in check_fields(wrong, log)[0]] == [False]


# The question agent was tested without this look-up. None of those questions sets it off, so its scores still stand.
@pytest.mark.parametrize("file", ["tasks.jsonl", "tasks_v2.jsonl"])
def test_the_old_questions_do_not_use_it(file):
    questions = [json.loads(line)["question"] for line in (EVALS / file).read_text().splitlines()]
    assert len(questions) >= 20 and [one for one in questions if places_in(one)] == []
