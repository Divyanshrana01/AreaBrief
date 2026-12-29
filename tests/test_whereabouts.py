# Tests for finding a building or a street by name. Fake replies, so nothing is sent.
import pytest

from areabrief import whereabouts
from areabrief.tools.postcode import PostcodeResult
from areabrief.whereabouts import find_place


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
