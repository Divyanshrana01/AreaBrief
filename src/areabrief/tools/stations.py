# BaseModel shapes the result, get_connection opens Postgres, ToolError is the failure reply.
from pydantic import BaseModel

from areabrief.db import get_connection
from areabrief.schemas import ToolError

# Most stations we return in one call. Keeps answers short and useful.
MAX_STATIONS = 10


# One station and how far away it is.
class Station(BaseModel):
    name: str
    atco_code: str
    distance_m: int


# The whole answer the agent gets back from the tool.
class StationsResult(BaseModel):
    easting: int
    northing: int
    stations: list[Station]  # nearest first
    source: str = "NaPTAN (DfT)"
    note: str = "Distance is straight-line, not walking or travel distance."


# Measure every station's straight-line distance to the point, nearest first.
# There are only about 2,700 stations, so checking them all is fast.
# Values go in as %(name)s parameters, never pasted into the text.
SQL = """
SELECT
    name,
    atco_code,
    round(sqrt((easting - %(e)s)::bigint ^ 2 + (northing - %(n)s)::bigint ^ 2))::int AS distance_m
FROM rail_stations
ORDER BY distance_m, name
LIMIT %(limit)s
"""


# Return the n nearest railway stations to a point (easting, northing from lookup_postcode).
def nearest_stations(easting: int, northing: int, n: int = 3) -> StationsResult | ToolError:
    """The n nearest railway stations (1 to 10, default 3) with straight-line distance in metres.
    easting and northing come from lookup_postcode."""
    # Check n first: the model chooses it, so it must stay sensible.
    if not 0 < n <= MAX_STATIONS:
        return ToolError(error=f"n must be between 1 and {MAX_STATIONS}, got {n}")

    # Everything that can fail is inside "try", so this tool never crashes.
    try:
        with get_connection() as conn:
            rows = conn.execute(SQL, {"e": easting, "n": northing, "limit": n}).fetchall()

        # Turn each database row into a Station.
        stations = [
            Station(name=name, atco_code=code, distance_m=distance)
            for name, code, distance in rows
        ]
        return StationsResult(easting=easting, northing=northing, stations=stations)
    except Exception as error:  # noqa: BLE001
        # Catching every error is on purpose: a tool must never crash.
        return ToolError(error=f"Station lookup failed: {error}")
