# Quick facts and map points around a postcode, straight from the data. No LLM is used here.
from math import ceil, cos, hypot, pi, radians, sin

import psycopg

from areabrief.db import get_connection
from areabrief.schemas import ToolError
from areabrief.tools import TOOLS
from areabrief.tools.groceries import MAX_RADIUS_M
from areabrief.tools.stops import KINDS

# Half the width of the square we load records for, in metres. Wider than the 1 km circle so the map looks full.
BOX_M = 2600

# Everything inside the square, as metres east (x) and north (y) of the postcode.
BOX = "easting BETWEEN %(e)s - %(b)s AND %(e)s + %(b)s AND northing BETWEEN %(n)s - %(b)s AND %(n)s + %(b)s"
POINTS = {
    "collisions": f"SELECT easting - %(e)s, northing - %(n)s, severity FROM collisions WHERE {BOX}",
    "stores": f"SELECT easting - %(e)s, northing - %(n)s, store_name FROM grocery_stores WHERE {BOX}",
    "stations": f"SELECT easting - %(e)s, northing - %(n)s, name FROM rail_stations WHERE {BOX}",
}

# The nearest shop, station and stops. Measured, rounded and sorted the way the look-ups do it, so a map always agrees with an answer.
NEAREST = """
SELECT easting - %(e)s, northing - %(n)s, {name},
    round(sqrt((easting - %(e)s)::bigint ^ 2 + (northing - %(n)s)::bigint ^ 2))::int AS metres
FROM {table} ORDER BY metres, {name} LIMIT 1
"""
SPOTS = {
    "store": NEAREST.format(name="store_name", table="grocery_stores"),
    "station": NEAREST.format(name="name", table="rail_stations"),
    # There are too many stops to measure them all, so only those in a square around the postcode.
    **{kind: NEAREST.format(name="name", table=f"transport_stops WHERE kind = '{kind}' AND {BOX}") for kind in KINDS},
}


# Turn "x metres east, y metres north of the postcode" into longitude and latitude for the web map.
# The British grid is a flat square laid on a round Earth, so its north is slightly turned from true north.
# Without the turn, dots in London would sit about 50 m off their street.
# shortcut: good to about 1 m within a few km of the postcode, use pyproj for longer distances.
def to_lon_lat(lat: float, lon: float, x: float, y: float) -> list[float]:
    phi = radians(lat)
    # How far the grid is turned here. It is zero on the grid's centre line, 2 degrees west.
    turn = radians(lon + 2) * sin(phi)
    east = x * cos(turn) + y * sin(turn)
    north = y * cos(turn) - x * sin(turn)
    # Metres in one degree. A degree of longitude gets shorter as you go north.
    metres_per_lat = 111133 - 560 * cos(2 * phi)
    metres_per_lon = 111413 * cos(phi) - 94 * cos(3 * phi)
    return [round(lon + east / metres_per_lon, 6), round(lat + north / metres_per_lat, 6)]


# Return the place, its quick facts and its map points, or a ToolError.
def around(postcode: str) -> dict | ToolError:
    place = TOOLS["lookup_postcode"](postcode)
    if isinstance(place, ToolError):
        return ToolError(error=f"We could not find the postcode {postcode}.")

    # Northern Ireland (BT postcodes) has its own map grid. Read as British grid numbers,
    # Belfast would land in Cheshire and show that area's facts.
    if place.postcode.startswith("BT"):
        return ToolError(error="AreaBrief does not cover Northern Ireland yet.")

    # Same tools as the agent, so these facts always agree with its answers.
    point = {"easting": place.easting, "northing": place.northing}
    station = TOOLS["nearest_stations"](**point, n=1)
    stores = TOOLS["nearby_groceries"](**point)
    collisions = TOOLS["get_collisions"](**point)
    # The sector is the postcode without its last two letters: "CH1 2HU" is in "CH1 2".
    prices = TOOLS["get_sale_prices"](place.postcode[:-2])
    if any(isinstance(result, ToolError) for result in (station, stores, collisions, prices)):
        return ToolError(error="The records database is not available.")

    with get_connection() as conn:
        values = {"e": place.easting, "n": place.northing, "b": BOX_M}
        rows = {name: conn.execute(sql, values).fetchall() for name, sql in POINTS.items()}

    # Each point becomes [longitude, latitude, severity or name, metres from the postcode].
    # Metres are rounded the way each tool does it, so "within 500 m" lights up exactly the points it counted.
    def locate(x: float, y: float) -> list[float]:
        return to_lon_lat(place.lat, place.lon, x, y)

    whole = {"collisions": ceil, "stores": round, "stations": round}
    points = {
        name: [[*locate(x, y), info, whole[name](hypot(x, y))] for x, y, info in found]
        for name, found in rows.items()
    }

    return {
        "postcode": place.postcode,
        "local_authority": place.local_authority,
        **point,
        "centre": [place.lon, place.lat],
        # The 1 km circle, as 181 points (the last one closes it), so it stays smooth when zoomed in.
        "circle": [locate(1000 * cos(i * pi / 90), 1000 * sin(i * pi / 90)) for i in range(181)],
        # Corners of the square we loaded, so the map can fade out everything beyond it.
        "box": [locate(x * BOX_M, y * BOX_M) for x, y in ((-1, -1), (1, -1), (1, 1), (-1, 1), (-1, -1))],
        "station": station.stations[0].model_dump(),
        "stores_1km": stores.total,
        "collisions_1km": collisions.total,
        "sector": prices.sector,
        "prices": [year.model_dump() for year in prices.years],
        "points": points,
    }


# The nearest shop, station and stops of each postcode, with their place on the map. A postcode we do not know is left out.
def nearest(postcodes: list[str]) -> dict | ToolError:
    found = {}
    try:
        with get_connection() as conn:
            for postcode in postcodes:
                place = TOOLS["lookup_postcode"](postcode)
                # Northern Ireland has its own map grid.
                if isinstance(place, ToolError) or place.postcode.startswith("BT"):
                    continue
                spots = []
                for kind, sql in SPOTS.items():
                    row = conn.execute(sql, {"e": place.easting, "n": place.northing, "b": MAX_RADIUS_M}).fetchone()
                    # The look-ups for shops and stops go no further than this.
                    if row and (kind == "station" or row[3] <= MAX_RADIUS_M):
                        x, y, name, metres = row
                        spots.append({"kind": kind, "name": name, "metres": metres, "centre": to_lon_lat(place.lat, place.lon, x, y)})
                found[postcode] = {"postcode": place.postcode, "centre": [place.lon, place.lat], "spots": spots}
    except psycopg.Error:
        return ToolError(error="The records database is not available.")
    return found
