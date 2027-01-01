# Finds where a town, a street, a house or a named building is, when there is no postcode.
# A house number is looked up in our own table of streets. For the rest it uses Photon, a free search over OpenStreetMap.
# Photon always gives its best guess, even a wrong one, so code only accepts a place whose name matches what was asked for.
# Universities have a list of their own, because Photon often picks one of their smaller sites.
import csv
import re
import threading
import time
from collections.abc import Iterable
from math import cos, hypot, radians
from pathlib import Path
from statistics import mean
from typing import NamedTuple
from urllib.parse import quote

import httpx
import psycopg

from areabrief.cache import get_or_fetch
from areabrief.db import get_connection
from areabrief.graph.baseline_b import find_postcodes
from areabrief.http import check_not_silent, get_json, was_silent
from areabrief.tools.postcode import PostcodeResult, lookup_postcode

PHOTON = "https://photon.komoot.io/api/"
# Photon turns away the default name of our web library, and quick bursts, so we send a plain name and wait in between.
HEADERS = {"User-Agent": "generic-client/1.0"}
SECONDS_BETWEEN = 1.2
# Buildings do not move, so an answer lasts 30 days.
CACHE_TTL_SECONDS = 30 * 24 * 60 * 60
# A building this far from the middle of the town belongs to another town.
MOST_KM = 10
# Two matches closer than this are parts of one street.
SAME_STREET_KM = 1
# Words that do not tell one place from another.
FILLER = {"the", "at", "in", "of", "and", "on", "upon", "under", "flat", "apartment", "apartments", "student", "students", "accommodation", "house", "room", "rooms"}
SHORT = {"st": "street", "rd": "road", "ave": "avenue", "ln": "lane", "dr": "drive", "cl": "close", "pl": "place", "sq": "square",
         "cres": "crescent", "gdns": "gardens", "terr": "terrace"}
# What can stand between two places. Only the first line is always a border, the others can also be a part of one name.
BETWEEN_PLACES = [re.compile(words, re.IGNORECASE) for words in (r"\s+and\s*/\s*or\s+|\s*/\s*|,?\s+or\s+", r",?\s+(?:and|&)\s+", r"\s*,\s*")]
# How many places one search looks in.
MOST_PLACES = 3
# A house number and its street, like "15 Raymond St" or "15a Raymond Street".
HOUSE = re.compile(r"(\d{1,5})[a-z]?,?\s+(\D.*)", re.IGNORECASE)
# The other side of a street often has another postcode, so its numbers count as this much further away.
OTHER_SIDE = 6
# Two parts of a street whose numbers are this close to the one we look for could both be right.
RIVAL = 10
# The first half of a postcode, like "M5" or "EC1A".
DISTRICT = re.compile(r"[A-Z]{1,2}\d[A-Z\d]?", re.IGNORECASE)
# Each university with the postcode of its main address, and the town to look for homes in. England comes from the
# government's register Get Information about Schools (December 2026, Open Government Licence). Wales, Scotland and the
# campuses, like "University of Salford MediaCity": the address each university gives itself.
LIST = Path(__file__).parent / "universities.csv"

_turn = threading.Lock()
_last = 0.0


# The telling words of a text, in their order. "15 Raymond St" gives ["raymond", "street"]: house numbers are mostly not in the data.
def _words(text: str) -> list[str]:
    words = re.findall(r"[a-z0-9]+", re.sub(r"['’]", "", text.lower()))
    return [word for word in (SHORT.get(word, word) for word in words if not word.isdigit()) if word not in FILLER]


# The same words without their order.
def telling(name: str) -> set[str]:
    return set(_words(name))


# The words that name a university or one of its campuses, in any order.
def _key(name: str) -> frozenset[str]:
    return frozenset(telling(name) - {"campus"})


with LIST.open(newline="") as file:
    UNIVERSITIES = {_key(row["name"]): row for row in csv.DictReader(file)}
LONGEST = max(map(len, UNIVERSITIES))  # the most words in one of these names


# The line of our list for a university or a campus: its name, postcode and town. None if the name is not on the list,
# because a wrong address is worse than none.
def listed(name: str) -> dict[str, str] | None:
    return UNIVERSITIES.get(_key(name))


# The universities and campuses that a text names, by their full names. The words of a name must stand together:
# "a room in Chester, 2 km from the University of Manchester" names only one.
def universities_in(text: str) -> list[str]:
    words, found, start = [{"uni": "university"}.get(word, word) for word in _words(text) if word != "campus"], {}, 0
    while start < len(words):
        # The longest name first, or a campus would be read as its university.
        end = next((end for end in range(min(start + LONGEST, len(words)), start, -1) if frozenset(words[start:end]) in UNIVERSITIES), None)
        if end:
            found[UNIVERSITIES[frozenset(words[start:end])]["name"]] = True
        start = end or start + 1
    return list(found)


def _ask(text: str) -> list[dict]:
    def fetch() -> list[dict]:
        global _last
        # One question at a time, with a pause, because this is a free service.
        with _turn:
            check_not_silent(PHOTON)
            time.sleep(max(0, _last + SECONDS_BETWEEN - time.monotonic()))
            _last = time.monotonic()
            try:
                # The box around Great Britain.
                reply = httpx.get(PHOTON, params={"q": text, "limit": 5, "lang": "en", "bbox": "-8.7,49.8,1.9,60.9"},
                                  headers=HEADERS, timeout=10)
            except httpx.TransportError:
                was_silent(PHOTON)
                raise
        reply.raise_for_status()
        return [one["properties"] | {"at": one["geometry"]["coordinates"]} for one in reply.json()["features"]]

    try:
        return get_or_fetch("photon5:" + text.lower(), CACHE_TTL_SECONDS, fetch)
    except (httpx.HTTPError, KeyError, ValueError, RuntimeError):
        return []  # no answer is the same as not found: the home is shown without a pin


# The nearest postcodes to a point, or an empty list if that fails: a home without a pin is better than no homes.
def _closest(lon: float, lat: float) -> list[dict]:
    url = f"https://api.postcodes.io/postcodes?lon={lon}&lat={lat}&limit=1&radius=2000"
    try:
        return get_or_fetch(f"nearest:{lon:.5f},{lat:.5f}", CACHE_TTL_SECONDS, lambda: get_json(url))["result"] or []
    except Exception:  # noqa: BLE001
        return []


# The postcode a text is about. For the first half of one, like "M5", it is the postcode closest to the middle of that part.
# Empty for anything else, like the name of a town.
def _code_of(place: str) -> str:
    codes, half = find_postcodes(place), place.strip().upper()
    if codes or not DISTRICT.fullmatch(half):
        return codes[0] if codes else ""
    try:
        middle = get_or_fetch("district:" + half, CACHE_TTL_SECONDS,
                              lambda: get_json(f"https://api.postcodes.io/outcodes/{half}"))["result"]
        return _closest(middle["longitude"], middle["latitude"])[0]["postcode"]
    except Exception:  # noqa: BLE001  it only looks like a postcode, or there was no answer
        return ""


# The town a postcode is in, like "Chester" for "CH1 3DN" or "CH1". Anything else is already a name.
def town_of(place: str) -> str:
    code = _code_of(place)
    if not code:
        return place
    try:
        found = get_or_fetch("town:" + code, CACHE_TTL_SECONDS,
                             lambda: get_json(f"https://api.postcodes.io/postcodes/{quote(code)}"))["result"]
    except Exception:  # noqa: BLE001  the caller says that the town was not found
        return ""
    # "bua" is the built-up area, like "Leeds (Leeds)". A village may have none, so its council area is used.
    return re.sub(r"\s*\(.*\)", "", found.get("bua") or found.get("admin_district") or "")


# The town to look for homes in, and whether the place is only a part of it: "Headingley" and "LS6 3AB" are parts of Leeds.
def town_around(place: str) -> tuple[str, bool]:
    if _code_of(place):
        town = town_of(place)
        return (town, True) if town else (place, False)
    best = next(iter(_areas(_ask(place))), None)
    if best is None:
        return place, False
    city = best.get("city") or ""
    part = bool(city) and not telling(best.get("name") or "") <= telling(city)
    return (city, True) if part else (place.split(",")[0].strip(), False)


# The spot of a postcode, or of the first half of one. None if the text names neither, or it does not exist.
def spot_of(place: str) -> PostcodeResult | None:
    code = _code_of(place)
    found = lookup_postcode(code) if code else None
    if not isinstance(found, PostcodeResult):
        return None
    # "M5" stays "M5", because nobody typed the postcode in the middle of it.
    return found if find_postcodes(place) else found.model_copy(update={"postcode": place.strip().upper()})


# How far apart two points are, in kilometres. Good enough within Great Britain.
def km_between(one: PostcodeResult, other: PostcodeResult) -> float:
    return hypot((one.lon - other.lon) * 111.3 * cos(radians(one.lat)), (one.lat - other.lat) * 111.2)


# The answers where someone can want to live, best first: a town, an area, a street or near a station.
# Anything else is left out, because a shop can be called anything.
# The middle of a council area can be far from the middle of its town: 4 km for Manchester.
# So when the best answer is an area, the town of the same name inside it goes first.
def _areas(answers: list[dict]) -> list[dict]:
    answers = [one for one in answers if one.get("osm_key") in ("place", "boundary", "railway") or one.get("type") == "street"]
    if not answers or not answers[0].get("extent"):
        return answers
    west, north, east, south = answers[0]["extent"]
    towns = [one for one in answers[1:] if one.get("osm_key") == "place" and one.get("name") == answers[0].get("name")
             and west <= one["at"][0] <= east and south <= one["at"][1] <= north]
    return towns[:1] + answers


# The place, as its nearest postcode, or None if nothing found has the right name.
# "town" only helps the search. With "near", a place more than MOST_KM away is skipped.
def find_place(name: str, town: str = "", near: PostcodeResult | None = None) -> PostcodeResult | None:
    wanted = telling(name)
    if not wanted:
        return None
    matches: list[PostcodeResult] = []
    for found in _ask(f"{name}, {town}") if town else _areas(_ask(name)):
        words = telling(" ".join(str(found.get(key) or "") for key in ("name", "street", "district", "city", "county")))
        # An area must match by its own name: "north London" is not North Greenford in London.
        own = telling(found.get("name") or "")
        if not wanted <= words or not (town or wanted <= own or own <= wanted):
            continue
        lon, lat = found["at"]
        closest = _closest(lon, lat)
        if closest:
            place = lookup_postcode(closest[0]["postcode"])
            if isinstance(place, PostcodeResult) and (near is None or km_between(place, near) <= MOST_KM):
                if not town:
                    return place  # a town is one place, so its first match counts
                matches.append(place)
    # Two streets can share a name. If they are far apart we cannot know which one it is, and a wrong pin is worse than none.
    if any(km_between(matches[0], other) > SAME_STREET_KM for other in matches[1:]):
        return None
    return matches[0] if matches else None


# One postcode of a street, its place on the British map grid, and the house numbers that have it. The name of a block of flats
# stands in the same table, without any numbers.
class Part(NamedTuple):
    postcode: str
    easting: int
    northing: int
    numbers: list[int]


# The name of a street the way our table writes it: "St. Anne's Rd" gives "ST ANNES ROAD".
def street_name(text: str) -> str:
    words = re.findall(r"[a-z0-9]+", re.sub(r"['’.]", "", text.lower()))
    return " ".join([*words[:-1], SHORT.get(words[-1], words[-1])]).upper() if words else ""


# The parts of a street that are near a place. The next town can have a street with the same name, so those in "town" win.
def parts_of(street: str, near: PostcodeResult, town: str) -> list[Part]:
    far = MOST_KM * 1000
    with get_connection() as conn:
        rows = conn.execute("SELECT town, postcode, easting, northing, numbers FROM street_numbers"
                            " WHERE street = %s AND easting BETWEEN %s AND %s AND northing BETWEEN %s AND %s",
                            (street, near.easting - far, near.easting + far, near.northing - far, near.northing + far)).fetchall()
    return [Part(*row[1:]) for row in [row for row in rows if row[0] == town.upper()] or rows]


# The part of a street that a house belongs to, and how far the nearest number we know is from it. 0 is the house itself.
# None if a street with the same name somewhere else has similar numbers, because then we cannot tell which one it is.
def nearest_part(parts: list[Part], number: int) -> tuple[Part, int] | None:
    found = sorted((min(abs(one - number) + OTHER_SIDE * (one % 2 != number % 2) for one in part.numbers), part) for part in parts if part.numbers)
    if not found:
        return None
    gap, best = found[0]
    if any(other <= gap + RIVAL and hypot(part.easting - best.easting, part.northing - best.northing) > SAME_STREET_KM * 1000
           for other, part in found[1:]):
        return None
    return best, gap


# Where a house is, from its number and its street, and whether that very number is on record. "town" is its post town.
# The place is None if there are two such streets. The whole answer is None if this is not a house in a street we know:
# only then is the map search worth a try. For two streets with one name, more than half of its guesses were over 1 km off.
def find_house(address: str, near: PostcodeResult, town: str = "") -> tuple[PostcodeResult | None, bool] | None:
    house = HOUSE.fullmatch(address.strip())
    try:
        parts = parts_of(street_name(house[2]), near, town) if house else []
    except psycopg.Error:
        parts = []  # the map search still works without our table
    if not parts:
        return None
    found = nearest_part(parts, int(house[1]))
    place = lookup_postcode(found[0].postcode) if found else None
    return (place, found[1] == 0) if isinstance(place, PostcodeResult) else (None, False)


# Where a home is when its advert gives the street and only the first half of the postcode, like "Mill Lane, Salford" and "M5".
# With a house number it is the part of the street with that number, else the part closest to the middle of the street. A block of
# flats is found by its name in the same way. It also says whether that is the home's own postcode: if that very number is on
# record, or if the block has only one. The answers mean the same as those of find_house.
def find_street(address: str, district: str, near: PostcodeResult) -> tuple[PostcodeResult | None, bool] | None:
    for text in address.split(",")[:3]:
        words = text.split()
        # The name of a building can stand before the street, like "The Edge Mill Lane", so leave out the first words one by one.
        for start in range(max(1, len(words) - 1)):
            name = " ".join(words[start:])
            house = HOUSE.fullmatch(name)
            try:
                parts = [part for part in parts_of(street_name(house[2] if house else name), near, "") if part.postcode.split()[0] == district]
            except psycopg.Error:
                return None
            if not parts:
                continue
            if house:
                best, gap = nearest_part(parts, int(house[1])) or (None, 0)
            else:
                east, north, gap = mean(part.easting for part in parts), mean(part.northing for part in parts), int(len(parts) > 1 or bool(parts[0].numbers))
                away = sorted((hypot(part.easting - east, part.northing - north), part) for part in parts)
                best = away[0][1] if away[-1][0] <= SAME_STREET_KM * 1000 else None
            found = lookup_postcode(best.postcode) if best else None
            return (found, gap == 0) if isinstance(found, PostcodeResult) else (None, False)
    return None


# The place someone wants to live in, as one point: their postcode, or the middle of a town. None if we cannot find it.
# Half a postcode is never searched by name, because the search would find a caravan called "M5" in another county.
def centre_of(where: str) -> PostcodeResult | None:
    return spot_of(where) or (None if DISTRICT.fullmatch(where.strip()) else find_place(where))


# The places on the form. Mostly that is one, and "Derby or Belper" are two. "And" and a comma can also be a part of one name, like
# "Brighton and Hove" or "Headingley, Leeds", so there the map decides. But two postcodes are never one place.
def each_place(where: str) -> list[str]:
    places = [where]
    for between in BETWEEN_PLACES:
        places = [part for place in places for part in
                  ([place] if between != BETWEEN_PLACES[0] and between.search(place) and len(find_postcodes(place)) < 2 and centre_of(place) else between.split(place))]
    return list(dict.fromkeys(filter(None, places))) or [where]


# Is this a whole county, like Kent? Then most of its towns are outside the circle in which we look for homes. The map service
# calls an old county "other", and does not know the size of each one.
def has_many_towns(place: str) -> bool:
    best = {} if _code_of(place) else next(iter(_areas(_ask(place))), {})
    box = best.get("extent")
    large = not box or min((box[2] - box[0]) * 111.3 * cos(radians(box[1])), (box[1] - box[3]) * 111.2) > 2 * MOST_KM
    return best.get("type") in ("county", "state", "other") and large


# The same place for the map. "postcode" is empty when it is the middle of a larger area.
def for_map(where: str) -> dict | None:
    at, code = centre_of(where), next(iter(find_postcodes(where)), "")
    return {"name": code or where, "postcode": code, "centre": [at.lon, at.lat]} if at else None


# The place that a need is measured to, like "University of Chester". Empty for the nearest station or shop, and for other needs.
def measured_to(measure: str) -> str:
    found = re.match(r"distance to (?!(?:the )?nearest\b)(?:the )?(.+)", measure.strip(), re.IGNORECASE)
    return found[1] if found else ""


# Where a university or a campus is. None if it is not on our list.
def university(name: str) -> PostcodeResult | None:
    row = listed(name)
    return spot_of(row["postcode"]) if row else None


# How far a point on the British map grid is from the university in a need, in a straight line: what was measured,
# the metres and the source. With no answer there are only words, which say why.
def to_university(measure: str, easting: int, northing: int) -> tuple:
    name = measured_to(measure)
    at = university(name)
    if at is None:
        return ("The postcode look-up failed, so we have no figure." if listed(name) else f"We do not know where {name} is.",)
    return f"{name}, {at.postcode}", round(hypot(easting - at.easting, northing - at.northing)), at.source


# The universities that some texts name, like needs or facts about the user, as places for the map.
def campuses(texts: Iterable[str]) -> list[dict]:
    names = dict.fromkeys(name for text in texts for name in universities_in(text))
    return [{"name": name, "postcode": at.postcode, "centre": [at.lon, at.lat]} for name in names if (at := university(name))]
