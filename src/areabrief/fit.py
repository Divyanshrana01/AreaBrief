# Shows where on the map every need nearby is met, like "within 1 km of a station and 3 km of the university".
# The map is cut into squares, and code checks each one against our own records. No AI is used. Rents, prices and crime
# are left out on purpose: this is about distances only, and it never says that an area is good or bad.
from collections.abc import Callable, Iterable, Sequence
from itertools import accumulate
from math import ceil, cos, floor, radians, sqrt
from typing import NamedTuple

import psycopg
from pydantic import BaseModel

from areabrief.around import to_lon_lat
from areabrief.db import get_connection
from areabrief.graph.plan import Rule
from areabrief.graph.team import MEETS, look_up_for
from areabrief.tools.postcode import PostcodeResult
from areabrief.tools.stops import KINDS
from areabrief.whereabouts import measured_to, university

# Squares on each side of the map. The page draws each one as a single dot and lets the browser smooth them.
SIDE = 192
# How far the map reaches from its middle, in metres. It gets wider when a home or the circle around a university needs it.
AROUND_M = 5000
# Wider than this, nothing on the map is "nearby" any more. The same goes for a need that allows a longer way.
MOST_M = 20_000

TABLES = {"station": "rail_stations WHERE", "store": "grocery_stores WHERE",
          **{kind: f"transport_stops WHERE kind = '{kind}' AND" for kind in KINDS}}


# The answer for the page.
class FitMap(BaseModel):
    words: str  # the needs that were checked, as part of a sentence
    reach_km: float  # how far from its middle the map was checked
    corners: list[list[float]]  # of the whole map: top left, top right, bottom right, bottom left
    rows: list[str]  # from north to south. A "1" is a square where every need is met
    bright: list[list[float]] | None  # two corners around those squares, or None if there are none


# One need: a kind of place or the name of a university, how near it must be, which number of them is right, and the words.
class Near(NamedTuple):
    kind: str
    name: str
    metres: float
    enough: Callable[[int], bool]
    words: str


# Read one need. None if it is not about how near something is.
def read_need(rule: Rule) -> Near | None:
    limit, name, wanted = f"{rule.compare} {rule.limit:,.10g}", measured_to(rule.measure), look_up_for(rule.measure)
    kinds = {"nearest_stations": "station", "nearby_groceries": "store", "nearest_stops": wanted and wanted.settings.get("kind")}
    kind = kinds.get(wanted.tool) if wanted else ""
    if rule.about != "place" or not (name or kind):
        return None
    if wanted and wanted.field == "total":
        radius = wanted.settings["radius_m"]
        return Near(kind, "", radius, lambda count: MEETS[rule.compare](count, rule.limit), f"{limit} grocery stores within {radius:,}\u00a0m")
    # "At most 1,000 m to a station" is met with one station that near, and "at least 1,000 m" with none.
    close = rule.compare in ("at most", "under")
    return Near(kind, name, rule.limit, lambda count: (count > 0) == close, f"{limit}\u00a0m to {rule.measure.removeprefix('Distance to ')}")


# Every place of one kind inside a square of the British map grid.
def places_in(kind: str, west: float, south: float, east: float, north: float) -> list[tuple[int, int]]:
    with get_connection() as conn:
        return conn.execute(f"SELECT easting, northing FROM {TABLES[kind]} easting BETWEEN %s AND %s AND northing BETWEEN %s AND %s",
                            (west, east, south, north)).fetchall()


# How many of these places are within some metres of the middle of each square.
# Each place marks only where its circle starts and ends in a row, and a running total fills in the squares between.
# So thousands of bus stops take no longer than a moment.
def count_near(places: Iterable[tuple[int, int]], metres: float, west: float, north: float, step: float) -> list[list[int]]:
    marks = [[0] * (SIDE + 1) for _ in range(SIDE)]
    for x, y in places:
        # Counted in squares from the corner of the map. The middle of the first square is at one half.
        right, down, reach = (x - west) / step - .5, (north - y) / step - .5, metres / step
        for row in range(max(0, ceil(down - reach)), min(SIDE - 1, floor(down + reach)) + 1):
            half = sqrt(reach ** 2 - (row - down) ** 2)
            first, last = max(0, ceil(right - half)), min(SIDE - 1, floor(right + half))
            if first <= last:
                marks[row][first] += 1
                marks[row][last + 1] -= 1
    return [list(accumulate(line))[:SIDE] for line in marks]


# The map around "middle", wide enough for the homes, which are [longitude, latitude] pairs.
# None if no need is about something nearby, or if one of them cannot be measured: a map without it would mislead.
def fit_map(rules: Sequence[Rule], middle: PostcodeResult | None, homes: Iterable[Sequence[float]] = ()) -> FitMap | None:
    needs = [need for rule in rules if (need := read_need(rule))]
    # Northern Ireland has its own map grid.
    if not needs or middle is None or middle.postcode.startswith("BT") or max(need.metres for need in needs) > MOST_M:
        return None
    named = {need.name: university(need.name) for need in needs if need.name}
    if None in named.values():
        return None

    # How far the map must reach to show each home, and the whole circle around each university.
    reach = [AROUND_M]
    reach += [max(abs(at.easting - middle.easting), abs(at.northing - middle.northing)) + (need.metres if need.enough(1) else 0) + 500
              for need in needs if (at := named.get(need.name))]
    reach += [1000 + max(abs(lon - middle.lon) * 111_300 * cos(radians(middle.lat)), abs(lat - middle.lat) * 111_200) for lon, lat in homes]
    half = max(reach)
    if half > MOST_M:
        return None

    west, north, step = middle.easting - half, middle.northing + half, 2 * half / SIDE
    met = [[True] * SIDE for _ in range(SIDE)]
    try:
        for need in needs:
            at, far = named.get(need.name), need.metres
            places = [(at.easting, at.northing)] if at else places_in(need.kind, west - far, north - 2 * half - far, west + 2 * half + far, north + far)
            counts = count_near(places[::len(places) // 200 + 1], far, west, north, step)
            # Mostly it only matters if there is a place near enough, not how many. So when these few cover the whole map, the
            # thousands of others change nothing. If not, all of them are counted.
            if need.enough(1) != need.enough(len(places)) or not all(map(all, counts)):
                counts = count_near(places, far, west, north, step)
            met = [[ok and need.enough(count) for ok, count in zip(*lines, strict=True)] for lines in zip(met, counts, strict=True)]
    except psycopg.Error:
        return None  # the homes still show without it

    def corner(column: int, row: int) -> list[float]:
        return to_lon_lat(middle.lat, middle.lon, column * step - half, half - row * step)

    used = [row for row, line in enumerate(met) if any(line)]
    columns = [column for column in range(SIDE) if any(line[column] for line in met)]
    *others, last = [need.words for need in needs]
    return FitMap(
        words=", ".join(others) + (", and " if others else "") + last, reach_km=round(half / 1000, 1),
        corners=[corner(0, 0), corner(SIDE, 0), corner(SIDE, SIDE), corner(0, SIDE)],
        rows=["".join("1" if ok else "0" for ok in line) for line in met],
        bright=[corner(columns[0], used[-1] + 1), corner(columns[-1] + 1, used[0])] if used else None)
