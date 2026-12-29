# Finds where a town, a street or a named building is, when there is no postcode.
# It uses Photon, a free search over OpenStreetMap. Photon always gives its best guess, even a wrong one,
# so code only accepts a place whose name matches what was asked for.
import re
import threading
import time
from math import cos, hypot, radians
from urllib.parse import quote

import httpx

from areabrief.cache import get_or_fetch
from areabrief.graph.baseline_b import find_postcodes
from areabrief.http import get_json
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
FILLER = {"the", "at", "in", "of", "and", "flat", "apartment", "apartments", "student", "students", "accommodation", "house", "room", "rooms"}
SHORT = {"st": "street", "rd": "road", "ave": "avenue", "ln": "lane"}

_turn = threading.Lock()
_last = 0.0


# The telling words of a name. "15 Raymond St" gives {"raymond", "street"}: house numbers are mostly not in the data.
def telling(name: str) -> set[str]:
    words = re.findall(r"[a-z0-9]+", re.sub(r"['’]", "", name.lower()))
    return {SHORT.get(word, word) for word in words if not word.isdigit()} - FILLER


def _ask(text: str) -> list[dict]:
    def fetch() -> list[dict]:
        global _last
        # One question at a time, with a pause, because this is a free service.
        with _turn:
            time.sleep(max(0, _last + SECONDS_BETWEEN - time.monotonic()))
            _last = time.monotonic()
            # The box around Great Britain.
            reply = httpx.get(PHOTON, params={"q": text, "limit": 5, "lang": "en", "bbox": "-8.7,49.8,1.9,60.9"},
                              headers=HEADERS, timeout=10)
        reply.raise_for_status()
        return [one["properties"] | {"at": one["geometry"]["coordinates"]} for one in reply.json()["features"]]

    try:
        return get_or_fetch("photon5:" + text.lower(), CACHE_TTL_SECONDS, fetch)
    except (httpx.HTTPError, KeyError, ValueError):
        return []  # no answer is the same as not found: the home is shown without a pin


# The nearest postcodes to a point, or an empty list if that fails: a home without a pin is better than no homes.
def _closest(lon: float, lat: float) -> list[dict]:
    url = f"https://api.postcodes.io/postcodes?lon={lon}&lat={lat}&limit=1&radius=2000"
    try:
        return get_or_fetch(f"nearest:{lon:.5f},{lat:.5f}", CACHE_TTL_SECONDS, lambda: get_json(url))["result"] or []
    except Exception:  # noqa: BLE001
        return []


# The town a postcode is in, like "Chester" for "CH1 3DN". Anything else is already a name.
def town_of(place: str) -> str:
    codes = find_postcodes(place)
    if not codes:
        return place
    try:
        found = get_or_fetch("town:" + codes[0], CACHE_TTL_SECONDS,
                             lambda: get_json(f"https://api.postcodes.io/postcodes/{quote(codes[0])}"))["result"]
    except Exception:  # noqa: BLE001  the caller says that the town was not found
        return ""
    # "bua" is the built-up area. A village may have none, so its council area is used.
    return found.get("bua") or found.get("admin_district") or ""


# The spot of a postcode, or None if the text names no postcode or it does not exist.
def spot_of(place: str) -> PostcodeResult | None:
    codes = find_postcodes(place)
    found = lookup_postcode(codes[0]) if codes else None
    return found if isinstance(found, PostcodeResult) else None


# How far apart two points are, in kilometres. Good enough within Great Britain.
def km_between(one: PostcodeResult, other: PostcodeResult) -> float:
    return hypot((one.lon - other.lon) * 111.3 * cos(radians(one.lat)), (one.lat - other.lat) * 111.2)


# The place, as its nearest postcode, or None if nothing found has the right name.
# "town" only helps the search. With "near", a place more than MOST_KM away is skipped.
def find_place(name: str, town: str = "", near: PostcodeResult | None = None) -> PostcodeResult | None:
    wanted = telling(name)
    if not wanted:
        return None
    matches: list[PostcodeResult] = []
    for found in _ask(f"{name}, {town}" if town else name):
        words = telling(" ".join(str(found.get(key) or "") for key in ("name", "street", "district", "city", "county")))
        if not wanted <= words:
            continue
        lon, lat = found["at"]
        closest = _closest(lon, lat)
        if closest:
            place = lookup_postcode(closest[0]["postcode"])
            if isinstance(place, PostcodeResult) and (near is None or km_between(place, near) <= MOST_KM):
                matches.append(place)
    # Two streets can share a name. If they are far apart we cannot know which one it is, and a wrong pin is worse than none.
    # A town is one place, so its first match counts.
    if town and any(km_between(matches[0], other) > SAME_STREET_KM for other in matches[1:]):
        return None
    return matches[0] if matches else None
