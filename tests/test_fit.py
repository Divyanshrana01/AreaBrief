# Tests for the map that shows where every need nearby is met. The places are made up, except in the last test.
import random
from math import hypot

import psycopg
import pytest

from areabrief import fit
from areabrief.graph.plan import Rule
from areabrief.tools.groceries import nearby_groceries
from areabrief.tools.postcode import PostcodeResult
from areabrief.tools.stations import nearest_stations

CHESTER = PostcodeResult(postcode="CH1 2HU", easting=340500, northing=366500, lat=53.1924, lon=-2.8921, local_authority="Cheshire West and Chester")
STATION = Rule(about="place", measure="Distance to the nearest railway station", compare="at most", limit=1000, unit="metres")
SHOPS = Rule(about="place", measure="Number of grocery stores within 800 metres", compare="at least", limit=2, unit="")
UNIVERSITY = Rule(about="place", measure="Distance to the University of Chester", compare="at most", limit=2000, unit="metres")
RENT = Rule(about="rent", measure="Rent", compare="at most", limit=700, unit="£ a month")


# Instead of the database: every kind of place has its own made-up points.
@pytest.fixture
def places(monkeypatch):
    points = {}
    monkeypatch.setattr(fit, "places_in", lambda kind, west, south, east, north: points.get(kind, []))
    monkeypatch.setattr(fit, "university", lambda name: CHESTER)
    return points


# Is the square around this point bright? x and y are metres east and north of the middle of the map.
def bright(found: fit.FitMap, x: float, y: float, half: int = fit.AROUND_M) -> bool:
    step = 2 * half / fit.SIDE
    return found.rows[int((half - y) / step)][int((x + half) / step)] == "1"


# The fast way of counting must give the same as measuring every square by itself.
@pytest.mark.parametrize("metres", (40, 400, 2500))
def test_counts_like_the_slow_way(metres):
    dice, west, north, step = random.Random(metres), 340000, 370000, 62.5
    points = [(west + dice.randint(-900, 12900), north - dice.randint(-900, 12900)) for _ in range(40)]
    slow = [[sum(hypot(west + (column + .5) * step - x, north - (row + .5) * step - y) <= metres for x, y in points)
             for column in range(fit.SIDE)] for row in range(fit.SIDE)]
    assert fit.count_near(points, metres, west, north, step) == slow


def test_one_need_is_a_circle(places):
    places["station"] = [(CHESTER.easting + 1000, CHESTER.northing)]
    found = fit.fit_map([STATION, RENT], CHESTER)
    assert bright(found, 1000, 0) and bright(found, 1900, 0) and bright(found, 1000, 900)
    assert not bright(found, -200, 0) and not bright(found, 1900, 900)
    # Only what is nearby is drawn, so the rent is not in the words.
    assert found.words == "at most 1,000\u00a0m to the nearest railway station" and found.reach_km == 5


# With more needs, only the part that meets all of them is bright.
def test_every_need_must_be_met(places):
    here = (CHESTER.easting, CHESTER.northing)
    places |= {"station": [here], "store": [here, (here[0] + 1000, here[1])]}
    found = fit.fit_map([STATION, SHOPS], CHESTER)
    # Two shops within 800 m are only between the shops.
    assert bright(found, 500, 0) and not bright(found, -500, 0) and not bright(found, 0, 900)
    assert found.words == "at most 1,000\u00a0m to the nearest railway station, and at least 2 grocery stores within 800\u00a0m"
    # "At least 500 m from a station" is the other way round.
    away = STATION.model_copy(update={"compare": "at least", "limit": 500})
    found = fit.fit_map([away], CHESTER)
    assert not bright(found, 0, 0) and not bright(found, 400, 0) and bright(found, 700, 0)


# The whole circle around the university fits on the map, however wide it is, and so does every home.
def test_the_map_is_wide_enough(places):
    found = fit.fit_map([UNIVERSITY.model_copy(update={"limit": 9000})], CHESTER)
    (west, north), _, (east, south), _ = found.corners
    assert (east - west) * 66.7 > 18 and (north - south) * 111.2 > 18
    assert found.rows[0].count("1") == 0 and found.rows[fit.SIDE // 2].count("1") > fit.SIDE * .9
    # A home 6 km north of the middle.
    places["station"] = [(CHESTER.easting, CHESTER.northing)]
    (_, north), _, (_, south), _ = fit.fit_map([STATION], CHESTER, [[CHESTER.lon, CHESTER.lat + 6 / 111.2]]).corners
    assert north > CHESTER.lat + 6 / 111.2 and south < CHESTER.lat


# The corners of the bright part, so the page can show all of it.
def test_the_bright_part(places):
    assert fit.fit_map([STATION], CHESTER).bright is None  # there is no station at all
    places["station"] = [(CHESTER.easting, CHESTER.northing)]
    (west, south), (east, north) = fit.fit_map([STATION], CHESTER).bright
    assert (east - west) * 66.7 == pytest.approx(2, abs=.15) and (north - south) * 111.2 == pytest.approx(2, abs=.15)
    assert west < CHESTER.lon < east and south < CHESTER.lat < north


# A few places can already cover the whole map. Then the thousands of others are not counted, because that would take seconds.
def test_a_long_distance_is_quick(places, monkeypatch):
    dice, counted, count = random.Random(1), [], fit.count_near
    places["station"] = [(CHESTER.easting + dice.randint(-9000, 9000), CHESTER.northing + dice.randint(-9000, 9000)) for _ in range(20_000)]
    monkeypatch.setattr(fit, "count_near", lambda some, *rest: counted.append(len(some)) or count(some, *rest))
    far = STATION.model_copy(update={"limit": 7000})
    assert {*"".join(fit.fit_map([far], CHESTER).rows)} == {"1"} and sum(counted) <= 200
    # Nowhere is that far from every station.
    assert {*"".join(fit.fit_map([far.model_copy(update={"compare": "at least"})], CHESTER).rows)} == {"0"}
    # Where a few places leave a gap, all of them are counted. So is every shop, because their number matters.
    counted.clear()
    fit.fit_map([STATION.model_copy(update={"limit": 60})], CHESTER)
    assert counted[-1] == 20_000
    places["store"], shops = places["station"], SHOPS.model_copy(update={"measure": "Number of grocery stores within 5000 metres", "limit": 300})
    assert "1" in "".join(fit.fit_map([shops], CHESTER).rows)


# Nothing 30 km away is "nearby", and looking that far would read the stops of half the country.
def test_too_far_to_be_nearby(places):
    places["station"] = [(CHESTER.easting, CHESTER.northing)]
    assert fit.fit_map([STATION.model_copy(update={"limit": 20_000})], CHESTER)
    assert fit.fit_map([STATION.model_copy(update={"limit": 30_000})], CHESTER) is None


# No map is better than one that leaves out a need, or that uses the wrong map grid.
def test_no_map(places, monkeypatch):
    assert fit.fit_map([RENT], CHESTER) is None
    assert fit.fit_map([STATION.model_copy(update={"measure": "Recorded crimes in the latest 12 months", "limit": 900})], CHESTER) is None
    assert fit.fit_map([STATION], CHESTER.model_copy(update={"postcode": "BT1 5GS"})) is None
    assert fit.fit_map([STATION], None) is None
    monkeypatch.setattr(fit, "university", lambda name: None)
    assert fit.fit_map([STATION, UNIVERSITY], CHESTER) is None

    def broken(*box):
        raise psycopg.OperationalError("no database")

    monkeypatch.setattr(fit, "places_in", broken)
    assert fit.fit_map([STATION], CHESTER) is None


# With the real records, the bright part must agree with the look-ups that check a home.
def test_agrees_with_the_look_ups(our_data):
    found = fit.fit_map([STATION, SHOPS], CHESTER)
    step, dice, seen = 2 * fit.AROUND_M / fit.SIDE, random.Random(1), set()
    for _ in range(60):
        row, column = dice.randrange(fit.SIDE // 4, fit.SIDE * 3 // 4), dice.randrange(fit.SIDE // 4, fit.SIDE * 3 // 4)
        x, y = CHESTER.easting - fit.AROUND_M + (column + .5) * step, CHESTER.northing + fit.AROUND_M - (row + .5) * step
        station = nearest_stations(round(x), round(y), n=1).stations[0].distance_m
        shops = nearby_groceries(round(x), round(y), radius_m=800).total
        assert (found.rows[row][column] == "1") == (station <= 1000 and shops >= 2)
        seen.add(found.rows[row][column])
    assert seen == {"0", "1"}
