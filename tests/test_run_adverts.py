# Tests for marking the advert reader. Made-up homes, so no page is opened and no AI is called.
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "evals"))

from run_adverts import mark, read_answers, summarise


def home(building="Maid Marian House", what="Classic Studio, single bed", kind="studio", rent=128, per="week", bedrooms=0):
    return {"building": building, "what": what, "kind": kind, "rent": rent, "per": per, "bedrooms": bedrooms}


RIGHT = home() | {"kind": ["studio"]}


def test_the_same_home_is_right():
    found = mark([RIGHT], [home()])
    assert (found["found"], found["missed"], found["invented"], found["wrong_details"]) == (1, [], [], [])
    # Some pages give a rent both ways, so either is right. Extra words in a name are fine too.
    assert mark([RIGHT], [home("Maid Marian", rent=554.67, per="month")])["found"] == 1


def test_a_wrong_rent_is_missed_and_invented():
    found = mark([RIGHT], [home(rent=148)])
    assert found["found"] == 0 and len(found["missed"]) == 1 and len(found["invented"]) == 1


def test_another_building_does_not_count():
    assert mark([RIGHT], [home("Avalon Court")])["found"] == 0
    assert mark([home("6 Brook Lane") | {"kind": ["studio"]}], [home("4 Brook Lane")])["found"] == 0


def test_the_type_and_the_bedrooms_are_marked_apart():
    assert mark([RIGHT], [home(kind="flat")])["wrong_details"] == ["Maid Marian House, Classic Studio, single bed: kind is flat"]
    assert mark([RIGHT], [home(bedrooms=2)])["wrong_details"] == ["Maid Marian House, Classic Studio, single bed: bedrooms is 2"]
    # Two types can both be fair, and an empty number of bedrooms is not marked.
    assert mark([home() | {"kind": ["studio", "flat"], "bedrooms": None}], [home(kind="flat", bedrooms=1)])["wrong_details"] == []


# Two rooms with one rent: each right answer takes the copied room with the closest name, and no room counts twice.
def test_rooms_with_the_same_rent():
    right = [home(what="Flat 1") | {"kind": ["flat"]}, home(what="Studio 2") | {"kind": ["studio"]}]
    found = mark(right, [home(what="Studio 2"), home(what="Flat 1", kind="flat")])
    assert found["found"] == 2 and found["wrong_details"] == []
    assert mark(right, [home(what="Flat 1", kind="flat")])["found"] == 1


def test_scores():
    records = {"1": {"marks": mark([RIGHT], [home(), home(rent=99)]), "stopped": 1, "usage": {}},
               "2": {"marks": mark([], []), "stopped": 0, "usage": {}}, "3": {"marks": mark([], [home()]), "stopped": 0, "usage": {}}}
    scores = summarise(records, {"1": [RIGHT], "2": [], "3": []})
    assert (scores["rooms_found"], scores["rooms_true"], scores["details_right"]) == (1.0, 0.333, 1.0)
    assert (scores["pages_all_right"], scores["rooms_on_pages_without_rents"], scores["stopped_by_code"]) == (1, 1, 1)


def test_reading_the_answers(tmp_path):
    sheet = tmp_path / "answers.csv"
    head = "page,building,what,kind,rent,per,bedrooms\n"
    sheet.write_text(head + "1,Maid Marian House,Classic Studio,studio | flat,£128.00,week,0\n2,none,,,,,\n")
    answers = read_answers(sheet, ["1", "2"])
    assert answers["2"] == [] and answers["1"][0]["kind"] == ["studio", "flat"] and answers["1"][0]["rent"] == 128
    # A page nobody has filled in stops the run. It must not count as a page without homes.
    with pytest.raises(SystemExit, match="page 3"):
        read_answers(sheet, ["1", "2", "3"])
    for wrong in ("1,A,Room,castle,128,week,0", "1,A,Room,room,,week,1", "1,A,Room,room,128,year,1"):
        sheet.write_text(head + wrong + "\n")
        with pytest.raises(SystemExit, match="line 2"):
            read_answers(sheet, ["1"])
