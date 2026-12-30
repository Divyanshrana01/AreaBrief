# Finds the nearest bus stop, or the nearest stop of a tram, metro or underground line.
from pydantic import BaseModel

from areabrief.db import get_connection
from areabrief.schemas import ToolError

# How far we look, in metres. A stop further away is no help to someone on foot.
MAX_M = 5000
KINDS = {"bus": "bus stop", "tram": "tram or underground stop"}


# One stop and how far away it is.
class Stop(BaseModel):
    name: str
    atco_code: str
    distance_m: int


# The whole answer.
class StopsResult(BaseModel):
    kind: str
    stops: list[Stop]  # nearest first, empty if there is none within MAX_M
    source: str = "NaPTAN (DfT)"
    note: str = "Distance is straight-line, not walking or travel distance. A stop in this list may have few services."


# There are over 360,000 stops. So the index first finds those in a square around the point, and only they are measured.
SQL = """
SELECT name, atco_code, distance_m FROM (
    SELECT name, atco_code, round(sqrt((easting - %(e)s)::bigint ^ 2 + (northing - %(n)s)::bigint ^ 2))::int AS distance_m
    FROM transport_stops
    WHERE kind = %(kind)s AND easting BETWEEN %(e)s - %(far)s AND %(e)s + %(far)s AND northing BETWEEN %(n)s - %(far)s AND %(n)s + %(far)s
) AS measured
WHERE distance_m <= %(far)s
ORDER BY distance_m, name LIMIT 3
"""


def nearest_stops(easting: int, northing: int, kind: str) -> StopsResult | ToolError:
    """The 3 nearest stops within 5 km with straight-line distance in metres. kind is "bus", or "tram" for trams,
    metros and undergrounds. easting and northing come from lookup_postcode."""
    if kind not in KINDS:
        return ToolError(error=f"kind must be bus or tram, got {kind}")
    try:
        with get_connection() as conn:
            rows = conn.execute(SQL, {"e": easting, "n": northing, "kind": kind, "far": MAX_M}).fetchall()
        return StopsResult(kind=kind, stops=[Stop(name=name, atco_code=code, distance_m=metres) for name, code, metres in rows])
    except Exception as error:  # noqa: BLE001
        # Catching every error is on purpose: a tool must never crash.
        return ToolError(error=f"Stop lookup failed: {error}")
