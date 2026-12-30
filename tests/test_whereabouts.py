# Tests for finding a building or a street by name. Fake replies, so nothing is sent.
import csv

import pytest

from areabrief import whereabouts
from areabrief.schemas import ToolError
from areabrief.tools.postcode import PostcodeResult
from areabrief.whereabouts import (
    UNIVERSITIES,
    campuses,
    centre_of,
    find_place,
    for_map,
    listed,
    measured_to,
    spot_of,
    telling,
    to_university,
    town_of,
)


def place(postcode, lat=53.48, lon=-2.28):
    return PostcodeResult(postcode=postcode, easting=1, northing=1, lat=lat, lon=lon, local_authority="Salford")


PLACES = {"M3 5JZ": place("M3 5JZ"), "M7 4AA": place("M7 4AA", 53.5), "CW6 9TU": place("CW6 9TU", 53.1, -2.6)}


@pytest.fixture
def photon(monkeypatch):
    found = []
    monkeypatch.setattr(whereabouts, "_ask", lambda text: found)
    monkeypatch.setattr(whereabouts, "get_json", lambda url: {"result": [{"postcode": "M7 4AA" if "lat=53.5" in url else "M3 5JZ" if "lon=-2.28" in url else "CW6 9TU"}]})
    monkeypatch.setattr(whereabouts, "lookup_postcode", lambda code: PLACES[code])
    return found


# The search always gives a best guess. Another building of the same company is not the right one.
def test_two_streets_with_one_name_are_not_guessed(photon):
    photon += [{"name": "Brook Lane", "at": [-2.28, 53.48]}, {"name": "Brook Lane", "at": [-2.2801, 53.5]}]
    assert find_place("6 Brook Lane", "Salford") is None
    # Two parts of one street are close together.
    photon[1] = {"name": "Brook Lane", "at": [-2.2801, 53.482]}
    assert find_place("6 Brook Lane", "Salford").postcode == "M3 5JZ"


def test_only_the_right_name_counts(photon):
    photon.append({"name": "X1 The Exchange", "street": "Elmira Way", "city": "Salford", "at": [-2.28, 53.48]})
    assert find_place("X1 The Campus", "Salford") is None
    assert find_place("X1 The Exchange", "Salford").postcode == "M3 5JZ"


def test_a_house_number_and_a_short_word_do_not_matter(photon):
    photon.append({"name": "Raymond Street", "city": "Chester", "at": [-2.28, 53.48]})
    assert find_place("15 Raymond St", "Chester").postcode == "M3 5JZ"
    assert find_place("15", "Chester") is None


# A street with the same name in another town is skipped.
def test_too_far_away_is_skipped(photon):
    photon.append({"name": "Brook Lane", "at": [-2.6, 53.1]})
    assert find_place("6 Brook Lane", "Salford", near=place("M5 4WT")) is None
    photon.append({"name": "Brook Lane", "at": [-2.28, 53.48]})
    assert find_place("6 Brook Lane", "Salford", near=place("M5 4WT")).postcode == "M3 5JZ"


# The middle of a council area can be far from the middle of its town. For Manchester it is 4 km.
def test_a_town_is_its_own_point_and_not_the_middle_of_its_area(photon):
    photon += [{"name": "Salford", "osm_key": "boundary", "at": [-2.6, 53.1], "extent": [-2.7, 53.6, -2.2, 53.0]},
               {"name": "Salford Quays", "osm_key": "place", "at": [-2.2801, 53.5]},
               {"name": "Salford", "osm_key": "place", "at": [-2.28, 53.48]}]
    assert find_place("Salford").postcode == "M3 5JZ"
    # A village with the same name in another part of the country is not the town.
    photon[0]["extent"] = [-2.7, 53.2, -2.5, 53.0]
    assert find_place("Salford").postcode == "CW6 9TU"
    # A shop can be called anything, so one building is not an area. When we look for a building in a town, it does count.
    photon[:] = [{"name": "Salford", "osm_key": "shop", "type": "house", "city": "Manchester", "at": [-2.28, 53.48]}]
    assert find_place("Salford") is None and find_place("Salford", "Manchester").postcode == "M3 5JZ"
    # People do say that they want to live near a station, or in a street. A canal is long, so it is no place at all.
    for kind, postcode in ({"osm_key": "railway"}, "M3 5JZ"), ({"osm_key": "highway", "type": "street"}, "M3 5JZ"), ({"osm_key": "waterway", "type": "other"}, None):
        photon[0] |= kind
        assert getattr(find_place("Salford"), "postcode", None) == postcode


# "north London" is not North Greenford in London. But a longer name, or an area with its town, is what they mean.
@pytest.mark.parametrize("asked, name, city, right", [("north Salford", "North Greenford", "Salford", False), ("Newcastle", "Newcastle upon Tyne", "", True),
                                                     ("Headingley, Leeds", "Headingley", "Leeds", True), ("Leeds", "Headingley", "Leeds", False)])
def test_part_of_a_name_is_not_enough(photon, asked, name, city, right):
    photon.append({"name": name, "city": city, "osm_key": "place", "at": [-2.28, 53.48]})
    assert bool(find_place(asked)) is right


# "M5" is the first half of a postcode. The place search knows a caravan with that name, 300 km away.
def test_a_postcode_district_is_a_place(photon, monkeypatch):
    photon += [{"name": "M5", "at": [-2.6, 53.1]}, {"name": "X9", "at": [-2.6, 53.1]}]
    asked = []

    def reply(url):
        asked.append(url.split("postcodes.io/")[1].split("?")[0])
        if "/outcodes/M5" in url:
            return {"result": {"longitude": -2.28, "latitude": 53.48}}
        if "/outcodes/" in url:
            raise OSError("404")
        return {"result": [{"postcode": "M3 5JZ"}]} if "?" in url else {"result": {"bua": "Salford"}}
    monkeypatch.setattr(whereabouts, "get_json", reply)
    # It keeps its short name, because nobody typed the postcode in the middle of it.
    assert (spot_of(" m5 ").postcode, spot_of("m5").lat) == ("M5", 53.48)
    assert town_of("M5") == "Salford" and asked[-1] == "postcodes/M3%205JZ"
    assert centre_of("M5").postcode == "M5"
    # Something that only looks like one has no place, and the caravan is not used instead.
    assert spot_of("X9") is None and centre_of("X9") is None and town_of("X9") == "X9" and spot_of("Salford") is None


# The map always gets the place they want to live in: their postcode, or the middle of a town.
def test_the_place_for_the_map(photon, monkeypatch):
    monkeypatch.setattr(whereabouts, "lookup_postcode", lambda code: PLACES.get(code, PLACES["M3 5JZ"]))
    photon.append({"name": "Salford", "osm_key": "place", "at": [-2.28, 53.48]})
    assert for_map("near m7 4aa") == {"name": "M7 4AA", "postcode": "M7 4AA", "centre": [-2.28, 53.5]}
    assert for_map("Salford") == {"name": "Salford", "postcode": "", "centre": [-2.28, 53.48]}
    assert for_map("Atlantis") is None


# A need can name a place to measure to. "The nearest" station or shop is looked up in another way.
def test_the_place_a_need_is_measured_to():
    assert measured_to("Distance to the University of Chester") == "University of Chester"
    assert measured_to("distance to Cardiff University") == "Cardiff University"
    for other in ("Distance to the nearest railway station", "Distance to nearest grocery store", "Number of grocery stores within 1000 metres", "Rent"):
        assert measured_to(other) == ""


# The words of the name count, not their order. A name we do not know is never guessed, because a wrong address is worse than none.
def test_distance_to_a_university(monkeypatch):
    asked = []
    spot = PostcodeResult(postcode="CH1 4BJ", easting=340100, northing=367200, lat=53.2, lon=-2.9, local_authority="Cheshire West and Chester")
    monkeypatch.setattr(whereabouts, "lookup_postcode", lambda code: asked.append(code) or spot)
    # 300 m east and 400 m north of it.
    for name in ("the University of Chester", "Chester University"):
        label, metres, source = to_university(f"Distance to {name}", 340400, 367600)
        assert (label, metres, source) == (f"{name.removeprefix('the ')}, CH1 4BJ", 500, "postcodes.io")
    assert asked == ["CH1 4BJ", "CH1 4BJ"]
    assert to_university("Distance to Hogwarts", 340400, 367600) == ("We do not know where Hogwarts is.",)
    assert len(asked) == 2


# When the postcode service is down, the university is not to blame. We do know where it is.
def test_a_failed_look_up_is_not_an_unknown_university(monkeypatch):
    monkeypatch.setattr(whereabouts, "lookup_postcode", lambda code: ToolError(error="timeout"))
    assert to_university("Distance to the University of Chester", 1, 1) == ("The postcode look-up failed, so we have no figure.",)
    assert to_university("Distance to Hogwarts", 1, 1) == ("We do not know where Hogwarts is.",)
    assert campuses(["Distance to the University of Chester"]) == []


# The map gets a pin for each university in the needs, once.
def test_universities_for_the_map(monkeypatch):
    monkeypatch.setattr(whereabouts, "lookup_postcode", lambda code: place(code))
    needs = ["Distance to the University of Salford", "Rent", "Distance to the University of Salford", "Distance to Hogwarts"]
    assert campuses(needs) == [{"name": "University of Salford", "postcode": "M5 4WT", "centre": [-2.28, 53.48]}]


# Every line of our list must be usable: a full postcode, a town to look for homes in, and no two names with the same words.
def test_the_list_of_universities():
    with whereabouts.LIST.open(newline="") as file:
        rows = list(csv.DictReader(file))
    assert list(rows[0]) == ["name", "postcode", "town"] and len(UNIVERSITIES) == len(rows) > 200
    assert all(whereabouts.find_postcodes(row["postcode"]) == [row["postcode"]] and row["town"].strip() for row in rows)


# A campus has its own address, which can be in another town. The word "campus" and the order of the words do not matter.
def test_a_campus_has_its_own_address():
    assert listed("University of Exeter")["town"] == "Exeter"
    for name in ("University of Exeter Penryn", "the Penryn campus of the University of Exeter", "University of Exeter Penryn Campus"):
        assert (listed(name)["postcode"], listed(name)["town"]) == ("TR10 9FE", "Penryn")
    assert listed("University of Exeter Moon campus") is None and listed("") is None


# Small words are in every page, so they must never decide that a page is about Newcastle upon Tyne or Stoke-on-Trent.
def test_small_words_do_not_name_a_town():
    assert telling("Newcastle upon Tyne") == {"newcastle", "tyne"} and telling("Stoke-on-Trent") == {"stoke", "trent"}
    assert telling("Newcastle-under-Lyme") == {"newcastle", "lyme"}
