# Tests for finding a building, a house or a street by name. Fake replies, so nothing is sent.
import csv
import os
import sys
from pathlib import Path

import httpx
import psycopg
import pytest

from areabrief import whereabouts
from areabrief.schemas import ToolError
from areabrief.tools.postcode import PostcodeResult
from areabrief.whereabouts import (
    UNIVERSITIES,
    Part,
    campuses,
    centre_of,
    each_place,
    find_house,
    find_place,
    find_street,
    for_map,
    has_many_towns,
    listed,
    measured_to,
    nearest_part,
    spot_of,
    street_name,
    telling,
    to_university,
    town_around,
    town_of,
)

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
import load_streets


def place(postcode, lat=53.48, lon=-2.28):
    return PostcodeResult(postcode=postcode, easting=1, northing=1, lat=lat, lon=lon, local_authority="Salford")


# The form can name more than one place. "And" and a comma can also be a part of one name, so there the map decides.
def test_each_place_on_the_form(monkeypatch):
    asked, known = [], ("Leeds,", "Brighton and Hove", "Headingley, Leeds", "Hyde Park, Leeds", "Salford/Manchester", "M3 5JZ and CH1 3DN", "Flat 2, M3 5JZ")
    monkeypatch.setattr(whereabouts, "centre_of", lambda name: asked.append(name) or (place("M3 5JZ") if name in known else None))
    for where, places in (("Leeds", ["Leeds"]), ("LS6 3DS", ["LS6 3DS"]), ("Andover", ["Andover"]), ("Orpington", ["Orpington"]),
                          ("Derby or Belper", ["Derby", "Belper"]), ("Leeds / York", ["Leeds", "York"]), ("Salford/Manchester", ["Salford", "Manchester"]), ("Bath and/or Bristol", ["Bath", "Bristol"])):
        assert each_place(where) == places, where
    # Nothing in these could be one name with "and" or a comma in it, so nobody was asked.
    assert asked == []
    for where, places in (("Brighton and Hove", ["Brighton and Hove"]), ("Headingley, Leeds", ["Headingley, Leeds"]), ("Flat 2, M3 5JZ", ["Flat 2, M3 5JZ"]),
                          ("Salford and Manchester", ["Salford", "Manchester"]), ("Leeds & York", ["Leeds", "York"]), ("Leeds, York, and Hull", ["Leeds", "York", "Hull"]),
                          ("Leeds, York or Hull", ["Leeds", "York", "Hull"]), ("Brighton and Hove or Worthing", ["Brighton and Hove", "Worthing"]),
                          ("Hyde Park, Leeds or York", ["Hyde Park, Leeds", "York"]), ("Leeds, or York", ["Leeds", "York"]), ("Leeds, and York", ["Leeds", "York"]),
                          # The map knows the first of two postcodes, but that says nothing about the second.
                          ("M3 5JZ and CH1 3DN", ["M3 5JZ", "CH1 3DN"]),
                          # Strange input stays one place, and a place is never empty.
                          (" or ", [" or "]), ("Leeds or ", ["Leeds"]), (",", [","]), ("Leeds or Leeds", ["Leeds"])):
        assert each_place(where) == places, where


# Letting agents list homes by town. The map knows that Kent is no town, and a place as small as Brighton and Hove is not a county,
# although the map calls it one. An area is [west, north, east, south].
def test_a_whole_county(monkeypatch):
    def kind(name="Kent", **answer):
        monkeypatch.setattr(whereabouts, "_ask", lambda text, *box: [{"name": name, "osm_key": "boundary", "at": [0.7, 51.2]} | answer] if answer else [])
        return has_many_towns(name)

    kent, brighton, wide_only = [0.03, 51.48, 1.45, 50.91], [-0.25, 50.89, -0.02, 50.80], [0.03, 51.28, 1.45, 51.20]
    assert kind(type="county", extent=kent) and kind(type="other", extent=kent) and kind(type="state", extent=kent) and kind(type="county")
    assert not kind(type="county", extent=brighton) and not kind(type="other", extent=wide_only) and not kind(type="city", extent=kent) and not kind()
    # A postcode is no county, and the map is not asked about it. Nor about a country: it knows a hamlet called Scotland.
    monkeypatch.setattr(whereabouts, "_ask", lambda text, *box: pytest.fail("no need to ask"))
    assert not has_many_towns("M3 5JZ") and has_many_towns("Scotland") and has_many_towns("UK")


# One answer of the map.
def area(name, kind, at, state="England", extent=None, **more):
    return {"name": name, "osm_key": "place", "type": kind, "state": state, "at": at, "extent": extent} | more


# A small map: for each text the places it knows. It also notes each question, and if that was only about a part of the country.
@pytest.fixture
def atlas(monkeypatch):
    def draw(answers):
        asked = []

        def ask(text, box=whereabouts.BRITAIN, most=5):
            asked.append((text, box != whereabouts.BRITAIN))
            west, north, east, south = box
            return [one for one in answers.get(text.lower(), []) if west <= one["at"][0] <= east and south <= one["at"][1] <= north][:most]

        monkeypatch.setattr(whereabouts, "_ask", ask)
        monkeypatch.setattr(whereabouts, "_closest", lambda lon, lat: [{"postcode": f"{lon} {lat}"}])
        monkeypatch.setattr(whereabouts, "lookup_postcode", lambda code: PostcodeResult(
            postcode=code, easting=1, northing=1, lon=float(code.split()[0]), lat=float(code.split()[1]), local_authority=""))
        return asked

    return draw


# A map with two towns called Newport. It does not know "Newport, Shropshire", because it has the name of the council there.
@pytest.fixture
def two_newports(atlas):
    newports = [area("Newport", "city", [-3.0, 51.59], "Wales", county="Newport"), area("Newport", "city", [-2.38, 52.77], county="Telford and Wrekin")]
    return atlas({
        "newport": newports, "shropshire": [area("Shropshire", "county", [-2.7, 52.6], extent=[-3.24, 53.0, -2.23, 52.3])],
        "headingley": [area("Headingley", "district", [-1.57, 53.82], city="Leeds", county="West Yorkshire")],
        "west yorkshire": [area("West Yorkshire", "county", [-1.7, 53.8], extent=[-2.17, 53.96, -1.2, 53.52])],
        "gwent": [area("Gwent", "county", [-3.0, 51.7], "Wales")], "york": [area("York", "city", [-1.08, 53.96]), area("York Hill", "district", [0.5, 51.2])],
        "essex": [area("Essex", "county", [0.5, 51.8], extent=[-0.02, 52.09, 1.3, 51.45])], "kent": [area("Kent", "county", [0.7, 51.2], extent=[0.03, 51.48, 1.45, 50.91])],
        # The map can give the name of a county first, and its outline only in a later answer.
        "lancashire": [area("Lancashire", "county", [-2.6, 53.9]), area("Lancashire", "other", [-2.6, 53.9], extent=[-3.1, 54.24, -2.05, 53.49])], "preston": [area("Preston", "city", [-2.7, 53.76])],
        # The map also knows the small area of the airport as Southend.
        "southend": [area("Southend", "district", [-0.01, 51.43], city="London", osm_value="suburb"), area("Southend", "other", [0.7, 51.57], osm_key="boundary", extent=[0.69, 51.58, 0.72, 51.56]), area("Southend-on-Sea", "city", [0.71, 51.54], osm_value="city")],
        # Inside the outline of Kent there are only two streets and a part of the town with this name.
        "bromley": [area("Bromley", "street", [0.3, 51.47], osm_key="highway"), area("Bromley Lane", "street", [0.07, 51.41], osm_key="highway"), area("Bromley Common", "district", [0.04, 51.38]),
                    area("Bromley", "district", [0.015, 51.4], city="London")],
        "mill lane": [area("Mill Lane", "street", [0.1, 51.2], osm_key="highway")]})


# Many people write the county or the country behind a town. That is one place, and it says which town of that name it is.
def test_a_town_and_its_county(two_newports):
    for where, lat in (("Newport", 51.59), ("Newport, Shropshire", 52.77), ("newport,shropshire", 52.77), ("Newport, Shropshire, UK", 52.77),
                       ("Newport, England", 52.77), ("Newport, Wales", 51.59), ("Newport, U.K.", 51.59)):
        assert each_place(where) == [where] and centre_of(where).lat == lat, where
        assert (town_around(where)[0].lower(), town_around(where)[1]) == ("newport", False) and not has_many_towns(where)
    # Southend-on-Sea is meant here, and not a Southend outside of the county. But old addresses also call places Kent that are now just
    # outside. Short names of counties are common too, and the map does not know them. Without any town it can be a street.
    for where, lat in (("Southend, Essex", 51.54), ("Bromley, Kent", 51.4), ("Preston, Lancs", 53.76), ("Mill Lane, Kent", 51.2)):
        assert each_place(where) == [where] and centre_of(where).lat == lat, where
    # An area with its county is still a part of its town.
    assert town_around("Headingley, West Yorkshire") == ("Leeds", True) and centre_of("Headingley, West Yorkshire").lat == 53.82
    # The county is asked about, and the town only inside it.
    two_newports.clear()
    centre_of("Newport, Shropshire")
    assert set(two_newports) == {("Shropshire", False), ("Newport", True)}


# Two towns stay two places. So do a town and a county without such a town, and a county without an outline proves nothing.
def test_a_list_is_not_a_town_and_its_county(two_newports):
    for where, places in (("Newport, York", ["Newport", "York"]), ("York, Shropshire", ["York", "Shropshire"]), ("York, Gwent", ["York", "Gwent"]), ("York, Kent", ["York", "Kent"]),
                          ("York, Scotland", ["York", "Scotland"]), ("Newport, Shropshire or York", ["Newport, Shropshire", "York"])):
        assert each_place(where) == places, where
    for strange in (",", "Newport,", ", Shropshire", " , , "):
        assert centre_of(strange) is None


# Many places share a name. Most people mean the largest one, but the map names a hamlet first if its name fits best.
def test_the_largest_place_of_a_name(atlas):
    def known(name, kind, at, where="district", **more):
        return area(name, where, at, osm_value=kind, **more)

    cheshire = [-2.9, 53.1, -2.6, 53.0]
    asked = atlas({
        "beeston": [known("Beeston", "hamlet", [-2.69, 53.12], extent=cheshire), known("Beeston", "village", [-0.29, 52.12]), known("Beeston", "suburb", [-1.57, 53.77]),
                    *[known("Beeston", "hamlet", [0.8, 52.7])] * 4, known("Beeston", "town", [-1.22, 52.93])],
        # The part of Manchester has a longer name. A hamlet that is called just so is not meant, and the parish around it neither.
        "chorlton": [known("Chorlton", "administrative", [-2.8, 53.03], osm_key="boundary", extent=cheshire), known("Chorlton", "village", [-2.81, 53.02], "city"), known("Chorlton", "political", [-2.3, 53.4], "other"),
                     known("Chorlton-cum-Hardy", "suburb", [-2.28, 53.44])],
        # The middle of a council area is not the middle of its town.
        "dudley": [known("Dudley", "administrative", [-2.1, 52.48], "city", osm_key="boundary", extent=[-2.2, 52.56, -2.0, 52.42]), known("Dudley", "town", [-2.08, 52.51])],
        # A town with a longer name is not meant if there is a part of a city with just this name.
        "stratford": [known("Stratford-upon-Avon", "town", [-1.71, 52.19]), known("Stratford", "suburb", [0.0, 51.54], city="London")],
        # But a county is larger than a part of a town.
        "somerset": [known("Somerset", "suburb", [-1.4, 54.9]), known("Somerset", "ceremonial", [-2.9, 51.1], "other", osm_key="boundary", extent=[-3.84, 51.5, -2.24, 50.82])],
        # The map has no place of this name, but it knows streets in the district that is called so.
        "harehills": [known("Harehills Lane", "secondary", [-1.5, 53.83], "street", osm_key="highway", city="Leeds", district="Chapeltown"), known("Harehills Lane", "secondary", [-1.52, 53.81], "street", osm_key="highway", city="Leeds", district="Harehills")],
        # A group of buildings is not as large as a county, although the map calls both "other".
        "uplands": [known("Uplands", "building_complex", [-1.8, 53.9], "other", extent=[-1.81, 53.91, -1.79, 53.89]), known("Uplands", "suburb", [-3.97, 51.62])],
        # People write it in three ways, and the map in one.
        **{text: [known("Media City Footbridge", "footway", [-2.31, 53.46], "street", osm_key="highway"), known("MediaCityUK", "neighbourhood", [-2.3, 53.47], "locality", city="Salford")]
           for text in ("mediacity", "media city", "mediacityuk")},
        # Our records do not cover Northern Ireland, so a place there is only meant if there is no other.
        "bangor": [known("Bangor", "city", [-5.67, 54.66], state="Northern Ireland"), known("Bangor", "city", [-4.13, 53.23], state="Wales")],
        "belfast": [known("Belfast", "city", [-5.93, 54.6], state="Northern Ireland")],
        # Nobody says the whole name, and for the short one the map gives only small places.
        "kingston": [known("Kingston", "village", [-0.03, 52.18])], "kingston upon thames": [known("Kingston upon Thames", "town", [-0.3, 51.41], city="London")]})
    for where, lat in (("Beeston", 52.93), ("Chorlton", 53.44), ("Dudley", 52.51), ("Stratford", 51.54), ("Somerset", 51.1), ("Harehills", 53.81), ("Uplands", 51.62), ("MediaCity", 53.47), ("Media City", 53.47), ("MediaCityUK", 53.47), ("Bangor", 53.23), ("Belfast", 54.6), ("Kingston", 51.41), (" kingston ", 51.41)):
        assert centre_of(where).lat == lat, where
    assert has_many_towns("Somerset") and town_around("Kingston") == ("London", True) and town_around("Harehills") == ("Leeds", True) and town_around("Media City") == ("Salford", True)
    # Each name is one question, because the map service is slow.
    asked.clear()
    centre_of("Beeston")
    assert asked == [("Beeston", False)]


# The name of the town can stand behind one of its parts. The map often knows only the council there, like Broxtowe for Beeston. So the
# place must be close to that town, and smaller.
def test_a_part_and_its_town(atlas):
    def known(name, kind, at, city="", **more):
        return area(name, "district", at, osm_value=kind, city=city, **more)

    beeston = [known("Beeston", "hamlet", [-2.69, 53.12]), known("Beeston", "town", [-1.22, 52.93], "Broxtowe")]
    asked = atlas({"beeston": beeston, "nottingham": [known("Nottingham", "city", [-1.15, 52.95])],
           "derby": [known("Derby", "city", [-1.47, 52.92]), known("Derby Road Station", "station", [-1.17, 52.95], "Nottingham", osm_key="railway")],
           "poole": [known("Poole", "town", [-1.98, 50.72])], "bournemouth": [known("Bournemouth", "town", [-1.88, 50.72])],
           "derby road": [known("Derby Road", "residential", [-1.2, 52.95], "Broxtowe", osm_key="highway") | {"type": "street"}],
           "derby, nottingham": [known("Derby Road", "residential", [-1.16, 52.95], "Nottingham", osm_key="highway") | {"type": "street"}],
           # A longer name can hold both towns, and a house near the second one can be called like the first.
           "manchester, leeds": [known("Manchester Leeds Road Station", "disused_station", [-2.25, 53.48], "Manchester", osm_key="railway")],
           "reading": [known("The Reading Room", "house", [-1.14, 51.75], "Oxford"), known("Reading House", "farm", [-1.2, 51.74], "Oxford"), known("Reading", "town", [-0.97, 51.45])], "oxford": [known("Oxford", "city", [-1.26, 51.75])],
           # The short name of a city does not make it small. An official name has more words, before or behind.
           "newcastle upon tyne": [known("Newcastle upon Tyne", "city", [-1.61, 54.98])], "gateshead": [known("Gateshead", "town", [-1.6, 54.96])],
           "london": [known("London", "city", [-0.13, 51.51])], "camden": [known("London Borough of Camden", "administrative", [-0.16, 51.55], "London", osm_key="boundary"), known("Camden Town", "town", [-0.14, 51.54], "London")],
           "kent": [known("Kent", "ceremonial", [0.7, 51.2], osm_key="boundary", extent=[0.03, 51.48, 1.45, 50.91]) | {"type": "other"}], "tunbridge wells": [known("Royal Tunbridge Wells", "town", [0.26, 51.13])],
           # This town is in another country than its city, and a road leads from one to the other.
           "saltney": [known("Saltney Junction", "junction", [-2.91, 53.18], "Chester", osm_key="railway"), known("Saltney", "town", [-2.95, 53.17])], "chester": [known("Chester", "city", [-2.89, 53.19])],
           "saltney, chester": [known("Chester Road", "primary", [-2.97, 53.16], "Bretton", osm_key="highway", district="Saltney") | {"type": "street"}],
           "harehills": [known("Harehills Lane", "secondary", [-1.52, 53.81], "Leeds", osm_key="highway", district="Harehills") | {"type": "street"}],
           "headingley, leeds": [known("Headingley", "suburb", [-1.57, 53.82], "Leeds")], "leeds, headingley": [known("Headingley", "suburb", [-1.57, 53.82], "Leeds")],
           "leeds": [known("Leeds", "city", [-1.55, 53.8])], "headingley": [known("Headingley", "suburb", [-1.57, 53.82], "Leeds")],
           "salford": [known("Salford", "city", [-2.29, 53.49], "Salford"), known("Salford", "administrative", [-2.39, 53.48], osm_key="boundary", extent=[-2.49, 53.55, -2.24, 53.42]) | {"type": "city"}],
           "manchester": [known("Manchester", "city", [-2.25, 53.48], "Manchester"), known("Manchester", "administrative", [-2.23, 53.44], osm_key="boundary") | {"type": "city"}],
           "manchester, salford": [known("Salford", "city", [-2.29, 53.49], "Salford", county="Greater Manchester")], "salford, manchester": [known("Salford", "city", [-2.29, 53.49], "Salford", county="Greater Manchester")],
           "sale": [known("Sale", "town", [-2.32, 53.42], "Trafford")], "stretford": [known("Stretford", "town", [-2.31, 53.45], "Trafford")]})
    # The town that they name is the one to look for homes in.
    assert each_place("Tunbridge Wells, Kent") == ["Tunbridge Wells, Kent"] and centre_of("Tunbridge Wells, Kent").lat == 51.13
    for where, lat, town in (("Gateshead, Newcastle", 54.96, "Newcastle"), ("Camden, London", 51.54, "London"), ("Beeston, Nottingham", 52.93, "Nottingham"), ("Derby Road, Nottingham", 52.95, "Nottingham"), ("Sale, Manchester", 53.42, "Manchester"),
                             ("Saltney, Chester", 53.17, "Chester"), ("Harehills, Leeds", 53.81, "Leeds"), ("Headingley, Leeds", 53.82, "Leeds"), ("Leeds, Headingley", 53.82, "Leeds"), ("Beeston, Nottingham, UK", 52.93, "Nottingham")):
        assert each_place(where) == [where] and centre_of(where).lat == lat and town_around(where) == (town, True), where
    assert each_place("Salford, Manchester") == ["Salford, Manchester"]
    # Two towns are two places, also if they are close together. So is a list, where each one could be a part of the next.
    for where in ("Derby, Nottingham", "Manchester, Leeds", "Reading, Oxford", "Poole, Bournemouth", "Manchester, Salford", "Beeston, Derby", "Sale, Stretford, Manchester"):
        assert each_place(where) == where.split(", "), where
    # For such a list the map is not asked about each pair, because that takes time.
    assert ("Sale, Stretford", True) not in asked


# What the map answers is kept for a month. Another box or another number of answers is another question.
def test_each_question_is_kept_for_itself(monkeypatch):
    kept, sent = [], []
    monkeypatch.setattr(whereabouts, "get_or_fetch", lambda key, seconds, fetch: kept.append(key) or fetch())
    monkeypatch.setattr(whereabouts, "SECONDS_BETWEEN", 0)
    monkeypatch.setattr(httpx, "get", lambda url, params, **more: sent.append(params) or httpx.Response(200, json={"features": []}, request=httpx.Request("GET", url)))
    for more in ({}, {"most": 20}, {"box": (-2.5, 53.6, -2.2, 53.4)}):
        whereabouts._ask("Beeston", **more)
    assert len(set(kept)) == 3
    assert [(one["limit"], one["bbox"]) for one in sent] == [(5, "-8.7,49.8,1.9,60.9"), (20, "-8.7,49.8,1.9,60.9"), (5, "-2.5,53.4,-2.2,53.6")]


PLACES = {"M3 5JZ": place("M3 5JZ"), "M7 4AA": place("M7 4AA", 53.5), "CW6 9TU": place("CW6 9TU", 53.1, -2.6)}


@pytest.fixture
def photon(monkeypatch):
    found = []
    monkeypatch.setattr(whereabouts, "_ask", lambda text, *box: found)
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
def test_a_town_is_its_own_point_and_not_the_middle_of_its_area(photon, monkeypatch):
    photon += [{"name": "Salford", "osm_key": "boundary", "osm_value": "administrative", "type": "city", "at": [-2.6, 53.1]},
               {"name": "Salford Quays", "osm_key": "place", "osm_value": "suburb", "at": [-2.2801, 53.5]},
               {"name": "Salford", "osm_key": "place", "osm_value": "city", "at": [-2.28, 53.48]}]
    looked_up = []
    monkeypatch.setattr(whereabouts, "lookup_postcode", lambda code: looked_up.append(code) or PLACES[code])
    assert find_place("Salford").postcode == "M3 5JZ"
    assert looked_up == ["M3 5JZ"]  # a town is one place, so the others need no look-up
    # A village with the same name in another part of the country is not the town.
    photon[2]["osm_value"] = "village"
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
                                                     ("Headingley Leeds", "Headingley", "Leeds", True), ("Crescent", "Salford Crescent", "", True), ("Headingley, Bristol", "Headingley", "Leeds", False),
                                                     ("Headingley, Leeds", "Headingley", "Leeds", True), ("Leeds", "Headingley", "Leeds", False)])
def test_part_of_a_name_is_not_enough(photon, asked, name, city, right):
    photon.append({"name": name, "city": city, "osm_key": "place", "at": [-2.28, 53.48]})
    assert bool(find_place(asked)) is right


# A street is not a town that it is named after. And a number is no name at all.
def test_no_guess_from_a_street_or_a_number(photon):
    photon.append({"name": "Lisbon Street", "osm_key": "highway", "type": "street", "city": "Salford", "at": [-2.28, 53.48]})
    assert find_place("Lisbon") is None and find_place("Lisbon St").postcode == "M3 5JZ"
    photon[0] = {"name": "Salford", "osm_key": "place", "type": "county", "at": [-2.28, 53.48]}
    assert town_around("12") == ("12", False) and not has_many_towns("12")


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
    # A town can stand before it. Two places stay two.
    for where in ("Salford M5", "salford, m5", "Ordsall, Salford, M5"):
        assert (spot_of(where).postcode, town_around(where), each_place(where)) == ("M5", ("Salford", True), [where])
    assert spot_of("Leeds and Salford, M5") is None and each_place("Salford M5 or M6") == ["Salford M5", "M6"]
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


# The map gets a pin for each university in the needs and in what they said about themselves, once.
def test_universities_for_the_map(monkeypatch):
    monkeypatch.setattr(whereabouts, "lookup_postcode", lambda code: place(code))
    needs = ["Distance to the University of Salford", "Rent", "Distance to the University of Salford", "Distance to Hogwarts", "Wants a flat"]
    assert campuses(needs) == [{"name": "University of Salford", "postcode": "M5 4WT", "centre": [-2.28, 53.48]}]
    assert [found["name"] for found in campuses([*needs, "Works at the University of Chester"])] == ["University of Salford", "University of Chester"]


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


# A street in three parts. Odd and even numbers often have different postcodes, because they face each other.
ROAD = [Part("CH2 1AB", 1000, 1000, [31, 39, 49]), Part("CH2 1AE", 1000, 1200, [6, 18]), Part("CH2 1AX", 1000, 1900, [90, 94, 104])]


# The same street is written in many ways in adverts.
@pytest.mark.parametrize("text, name", [("Raymond St", "RAYMOND STREET"), ("St. Anne's Rd", "ST ANNES ROAD"), ("  brook   lane ", "BROOK LANE"),
                                        ("Stockport Rd", "STOCKPORT ROAD"), ("The Avenue", "THE AVENUE")])
def test_the_name_of_a_street(text, name):
    assert street_name(text) == name


# The nearest number on the same side of the street gives the postcode.
@pytest.mark.parametrize("number, postcode, gap", [(6, "CH2 1AE", 0), (8, "CH2 1AE", 2), (33, "CH2 1AB", 2), (32, "CH2 1AB", 7), (100, "CH2 1AX", 4)])
def test_a_house_number_gives_the_postcode(number, postcode, gap):
    part, off = nearest_part(ROAD, number)
    assert (part.postcode, off) == (postcode, gap)


# Two streets can share a name. A wrong pin is worse than none.
def test_the_same_number_in_two_streets_is_not_guessed():
    other = Part("CH3 6BW", 9000, 1000, [2, 4, 10])
    assert nearest_part([*ROAD, other], 6) is None
    # Nobody would mix up number 100 of the long road with a street that ends at 10.
    assert nearest_part([*ROAD, other], 100)[0].postcode == "CH2 1AX"
    assert nearest_part([], 6) is None


def test_a_house_is_found_by_its_number(monkeypatch):
    asked = []
    monkeypatch.setattr(whereabouts, "parts_of", lambda street, near, town: asked.append(street) or ROAD)
    monkeypatch.setattr(whereabouts, "lookup_postcode", lambda code: place(code))
    near = place("CH1 1AA")
    at, sure = find_house("6 Liverpool Road", near)
    assert (at.postcode, sure, asked) == ("CH2 1AE", True, ["LIVERPOOL ROAD"])
    # That number is not on record, but its neighbours are.
    assert find_house("8a Liverpool Rd", near)[1] is False
    # A name without a number, and a number without a street. The map search may know these.
    for text in ("The Towpath", "Liverpool Road", "8", "X1 Chapel Street"):
        assert find_house(text, near) is None


# "No pin" is an answer too. It must not be mixed up with a street that is not in our table, which the map search may know.
def test_two_streets_with_one_name_give_no_pin(monkeypatch):
    streets = {"BROOK LANE": [Part("CH2 2AP", 1000, 1000, [2, 8]), Part("CH64 7TA", 9000, 1000, [4, 6])], "NEW ROAD": []}
    monkeypatch.setattr(whereabouts, "parts_of", lambda street, near, town: streets[street])
    assert find_house("5 Brook Lane", place("CH1 1AA")) == (None, False)
    assert find_house("5 New Road", place("CH1 1AA")) is None


# A letting agent names the street and only the first half of the postcode. The pin is then the part closest to the middle of
# the street. The same street name in another part of the town does not count.
SPREAD = [Part("M5 4AA", 1000, 1000, [2, 4]), Part("M5 4AB", 1300, 1000, [20, 22]), Part("M5 4AC", 1700, 1000, [60]), Part("M7 1ZZ", 1200, 1000, [21])]


@pytest.mark.parametrize("address, postcode, sure", [
    ("Mill Lane, Salford", "M5 4AB", False), ("22 Mill Lane, Salford", "M5 4AB", True), ("61 Mill Lane, Salford", "M5 4AC", False),
    # The name of the building can stand before the street, with a comma or without one.
    ("Quay 9, Mill Lane, Salford", "M5 4AB", False), ("The Edge Mill Lane, Salford", "M5 4AB", False), ("47 Life Building 4 Mill Lane, Salford", "M5 4AA", True),
])
def test_a_street_with_half_a_postcode(monkeypatch, address, postcode, sure):
    monkeypatch.setattr(whereabouts, "parts_of", lambda street, near, town: SPREAD if street == "MILL LANE" else [])
    monkeypatch.setattr(whereabouts, "lookup_postcode", place)
    at, exact = find_street(address, "M5", place("M5 1AA"))
    assert (at.postcode, exact) == (postcode, sure)


# Blocks of flats stand in the same table by their name, without house numbers. With one postcode in this part of the town, that is
# the block's own. A large block has a few, and then the one in the middle is only close.
@pytest.mark.parametrize("address, postcode, sure", [
    ("Clarence House, The Boulevard, Leeds", "LS10 1LL", True), ("Apartment 18, Lightbox, Salford", "LS10 2AE", False),
    ("Clarence House Mill Lane, Salford", "LS10 9AA", False),  # without a comma, the street behind the name is found
    ("12 Clarence House, Salford", None, False),  # 12 is a flat here, so it must not break the search for house numbers
])
def test_a_block_of_flats_by_its_name(monkeypatch, address, postcode, sure):
    blocks = {"CLARENCE HOUSE": [Part("LS10 1LL", 1000, 1000, []), Part("LS1 1AA", 1500, 1000, [])], "MILL LANE": [Part("LS10 9AA", 1200, 1000, [3])],
              "LIGHTBOX": [Part("LS10 2AD", 1000, 1000, []), Part("LS10 2AE", 1050, 1000, []), Part("LS10 2AF", 1090, 1000, [])]}
    monkeypatch.setattr(whereabouts, "parts_of", lambda street, near, town: blocks.get(street, []))
    monkeypatch.setattr(whereabouts, "lookup_postcode", place)
    at, exact = find_street(address, "LS10", place("LS1 1AA")) or (None, False)
    assert (at and at.postcode, exact) == (postcode, sure)


# The middle of a very long street says little about a home in it, and no pin is better than a wrong one. A street that we do not
# know is another case: there the map search is worth a try.
def test_a_street_without_a_pin(monkeypatch):
    streets = {"LONG ROAD": [Part("M5 4AA", 0, 0, [1]), Part("M5 4AB", 2100, 0, [300])], "MILL LANE": SPREAD}
    monkeypatch.setattr(whereabouts, "parts_of", lambda street, near, town: streets.get(street, []))
    monkeypatch.setattr(whereabouts, "lookup_postcode", place)
    near = place("M5 1AA")
    assert find_street("Long Road, Salford", "M5", near) == (None, False)
    assert find_street("299 Long Road, Salford", "M5", near)[0].postcode == "M5 4AB"  # its number says which end of the road
    assert find_street("Mill Lane, Salford", "M50", near) is None and find_street("Lightbox, Salford", "M5", near) is None
    monkeypatch.setattr(whereabouts, "lookup_postcode", lambda code: ToolError(error="down"))
    assert find_street("Mill Lane, Salford", "M5", near) == (None, False)

    def fail(street, near, town):
        raise psycopg.OperationalError("down")

    monkeypatch.setattr(whereabouts, "parts_of", fail)
    assert find_street("Mill Lane, Salford", "M5", near) is None


# Letting agents list homes by town. So for an area or a postcode we need its town, and must then keep only what is near.
@pytest.mark.parametrize("asked, found, town, part", [
    ("Headingley", {"osm_key": "place", "name": "Headingley", "city": "Leeds"}, "Leeds", True),
    ("Didsbury, Manchester", {"osm_key": "place", "name": "Didsbury", "city": "Manchester"}, "Manchester", True),
    ("Salford", {"osm_key": "place", "name": "Salford", "city": "Salford"}, "Salford", False),
    ("Brighton", {"osm_key": "place", "name": "Brighton", "city": "Brighton and Hove"}, "Brighton", False),
    ("Newcastle", {"osm_key": "place", "name": "Newcastle upon Tyne"}, "Newcastle", False),
    ("Bath, Somerset", {"osm_key": "place", "name": "Bath", "county": "Bath and North East Somerset"}, "Bath", False),
    # The place search did not answer. Then the words of the user are all we have.
    ("Headingley, Leeds", None, "Headingley, Leeds", False),
])
def test_the_town_around_a_place(photon, asked, found, town, part):
    photon += [found | {"at": [-2.28, 53.48]}] if found else []
    assert town_around(asked) == (town, part)


# The map gives the council, and nobody lists homes under "Trafford". Then the built-up area of the nearest postcode says which town it is.
@pytest.mark.parametrize("asked, name, council, area_there, town, part", [
    ("Sale", "Sale", "Trafford", "Sale", "Sale", False), ("Leamington Spa", "Royal Leamington Spa", "Warwick", "Royal Leamington Spa", "Leamington Spa", False),
    ("Shelthorpe", "Shelthorpe", "Charnwood", "Loughborough", "Loughborough", True), ("Ashford, Surrey", "Ashford", "Borough of Spelthorne", "Ashford (Spelthorne)", "Ashford", False),
    # Leeds is a real town, and its lists also hold homes in the small towns around it. So is a town that they name themselves.
    ("Pudsey", "Pudsey", "Leeds", "Pudsey", "Leeds", True), ("Cheadle, Stockport", "Cheadle", "Stockport", "Cheadle", "Stockport", True),
    # A village has no built-up area, so all we have is the council.
    ("Upton", "Upton", "Trafford", None, "Trafford", True),
])
def test_a_council_is_not_a_town(photon, monkeypatch, asked, name, council, area_there, town, part):
    photon.append({"osm_key": "place", "name": name, "city": council, "at": [-2.28, 53.48], "county": "Surrey"})
    monkeypatch.setattr(whereabouts, "get_json", lambda url: {"result": [{"postcode": "M3 5JZ", "bua": area_there, "admin_district": "Trafford"}]})
    assert town_around(asked) == (town, part)
    # No answer from there: then it stays as the map says.
    monkeypatch.setattr(whereabouts, "_closest", lambda lon, lat: [])
    assert town_around(asked) == (council, True)


# A whole address is a part of its town too.
def test_the_town_around_an_address(photon):
    photon.append({"osm_key": "place", "osm_value": "house", "type": "house", "street": "Raymond Street", "city": "Chester", "at": [-2.28, 53.48]})
    assert town_around("15 Raymond Street, Chester") == ("Chester", True) and find_place("15 Raymond Street, Chester").postcode == "M3 5JZ"


def test_the_town_around_a_postcode(monkeypatch):
    # Our source writes "Leeds (Leeds)" when two places in the country have one name. Nobody else calls the town that.
    towns = {"LS6 3AB": {"bua": "Leeds (Leeds)", "admin_district": "Leeds"}, "CH1 3DN": {"bua": "Chester", "admin_district": "Cheshire West and Chester"},
             "NG12 5AA": {"bua": None, "admin_district": "Rushcliffe"}}
    monkeypatch.setattr(whereabouts, "get_json", lambda url: {"result": next(row for code, row in towns.items() if code.replace(" ", "%20") in url)})
    assert town_around("ls6 3ab") == ("Leeds", True) and town_of("LS6 3AB") == "Leeds"
    assert town_around("CH1 3DN") == ("Chester", True) and town_of("NG12 5AA") == "Rushcliffe"

    def fail(url):
        raise RuntimeError("down")

    monkeypatch.setattr(whereabouts, "get_json", fail)
    assert town_around("CH1 3DN") == ("CH1 3DN", False)


# A separate schema just for this test, so the real table is never touched.
@pytest.fixture
def streets(monkeypatch):
    url = os.environ.get("DATABASE_URL")
    if not url:
        pytest.skip("needs Postgres: run with uv run --env-file .env pytest")
    with psycopg.connect(url, autocommit=True) as conn:
        conn.execute("DROP SCHEMA IF EXISTS test_streets CASCADE")
        conn.execute("CREATE SCHEMA test_streets")
        conn.execute("SET search_path TO test_streets")
        conn.execute(load_streets.CREATE_TABLE)
        with conn.cursor() as cur:
            cur.executemany("INSERT INTO street_numbers VALUES (%s, %s, %s, %s, %s, %s)", [
                ("BROOK LANE", "CH2 2AP", "CHESTER", 1000, 1000, [3, 4, 8]), ("BROOK LANE", "CH64 7TA", "NESTON", 9000, 1000, [2, 4, 6]),
                ("BROOK LANE", "LL12 0AB", "WREXHAM", 1000, 30000, [4])])
    monkeypatch.setattr(whereabouts, "get_connection", lambda: psycopg.connect(url, options="-c search_path=test_streets"))
    yield
    with psycopg.connect(url, autocommit=True) as conn:
        conn.execute("DROP SCHEMA test_streets CASCADE")


# Two towns near each other can have a street with the same name. The town in the advert tells which one it is.
def test_the_town_tells_streets_apart(streets):
    def codes(town):
        return sorted(part.postcode for part in whereabouts.parts_of("BROOK LANE", place("CH1 1AA"), town))

    assert codes("Chester") == ["CH2 2AP"]
    assert codes("") == codes("Upton") == ["CH2 2AP", "CH64 7TA"]  # the one near Wrexham is too far away to count


# Without the table, homes are still found by the map search.
def test_no_street_table_is_no_problem(monkeypatch):
    def fail():
        raise psycopg.OperationalError("down")

    monkeypatch.setattr(whereabouts, "get_connection", fail)
    assert find_house("6 Liverpool Road", place("CH1 1AA")) is None


# The house number as the sales files write it. A number in the name of a building is not the number of the house.
@pytest.mark.parametrize("paon, numbers", [("8", [8]), ("47B", [47]), ("THE COACH HOUSE, 18", [18]), ("15 - 17", [15, 17]), ("BLOCK 2, 45", [45]),
                                           ("SALIX TREE FARM", []), ("", []), ("ASPECT 14", []), ("UNIT 3", [])])
def test_reading_house_numbers(paon, numbers):
    assert load_streets.house_numbers(paon) == numbers


# The name of a block of flats as the sales files write it. A number behind it can be a part of the name or a house number, so both
# are kept. A name like "Block B" is not a name, and one house alone is nobody's business.
@pytest.mark.parametrize("paon, saon, names", [
    ("CLARENCE HOUSE", "FLAT 6", {"CLARENCE HOUSE"}), ("CLARENCE HOUSE, 12 - 14", "FLAT 6", {"CLARENCE HOUSE"}), ("ASPECT 14", "1", {"ASPECT 14", "ASPECT"}),
    ("HALLMARK TOWER 6", "FLAT 24", {"HALLMARK TOWER 6", "HALLMARK TOWER"}), ("B14 SAXTON", "", {"SAXTON"}), ("BLOCK 9 THE HICKING BUILDING", "3", {"THE HICKING BUILDING"}),
    ("ST. ANNE'S CT", "2", {"ST ANNES CT"}), ("BLOCK B", "FLAT 2", set()), ("UNIT 3", "FLAT 1", set()), ("THE BUILDING", "1", set()),
    ("12", "FLAT 1", set()), ("ROSE COTTAGE", "", set()), ("2 THE COURTYARD", "", {"THE COURTYARD"}), ("", "", set())])
def test_reading_the_names_of_blocks(paon, saon, names):
    assert load_streets.block_names(paon, saon) == names


# The universities that a question names. The words of a name stand together, so "Chester" and "university" far apart are not one.
@pytest.mark.parametrize(("text", "names"), [
    ("How far is S11 8HW from the University of Sheffield?", ["University of Sheffield"]),
    ("is CH2 1AE close to uni of chester", ["University of Chester"]),
    ("a room in Chester, 2 km from the University of Manchester", ["University of Manchester"]),
    ("Manchester Metropolitan University or the University of Manchester?", ["Manchester Metropolitan University", "University of Manchester"]),
    ("How far is M50 2EQ from the University of Salford MediaCity campus?", ["University of Salford MediaCity"]),
    ("from Queen's University to the University of St Andrews", ["University of St Andrews"]),
    ("Which homes near M1 1AE are close to a university?", []),
    ("How much recorded crime is there near CH1 3DN?", []),
])
def test_universities_in_a_question(text, names):
    assert whereabouts.universities_in(text) == names


# The map search is asked one question at a time. When it does not answer, a list of buildings must not wait for each of them.
def test_a_silent_map_search_is_asked_once(monkeypatch):
    asked = []

    def no_answer(*args, **settings):
        asked.append(settings["params"]["q"])
        raise httpx.ConnectTimeout("too slow")

    monkeypatch.setattr(whereabouts.httpx, "get", no_answer)
    monkeypatch.setattr(whereabouts, "SECONDS_BETWEEN", 0)
    assert [whereabouts.find_place(name, "Chester") for name in ("Hill House", "Mill House", "Old Mill")] == [None, None, None]
    assert asked == ["Hill House, Chester"]
