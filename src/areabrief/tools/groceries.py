# BaseModel shapes the result, get_connection opens Postgres, ToolError is the failure reply.
from pydantic import BaseModel

from areabrief.db import get_connection
from areabrief.schemas import ToolError

# Largest search radius we allow, in metres. Keeps every query small and quick.
MAX_RADIUS_M = 5000
# Most stores we list in one answer. The total count is always given in full.
MAX_LISTED = 25


# One store and how far away it is.
class Store(BaseModel):
    store_name: str
    retailer: str
    fascia: str | None  # the brand on the sign, like "Tesco Express"
    size_band: str | None
    distance_m: int


# The whole answer the agent gets back from the tool.
class GroceriesResult(BaseModel):
    easting: int
    northing: int
    radius_m: int
    total: int  # how many stores are within the radius
    stores: list[Store]  # nearest first, at most MAX_LISTED
    source: str = "GEOLYTIX Retail Points"
    note: str = "Distance is straight-line, not walking or travel distance."


# Every store inside the circle, nearest first.
# Values go in as %(name)s parameters, never pasted into the text.
SQL = """
SELECT store_name, retailer, fascia, size_band, distance_m
FROM (
    SELECT
        store_name, retailer, fascia, size_band,
        round(sqrt((easting - %(e)s)::bigint ^ 2 + (northing - %(n)s)::bigint ^ 2))::int
            AS distance_m
    FROM grocery_stores
) AS measured
WHERE distance_m <= %(r)s
ORDER BY distance_m, store_name
"""


# Return grocery stores within radius_m metres (straight-line) of a point.
# easting and northing come from lookup_postcode.
def nearby_groceries(
    easting: int, northing: int, radius_m: int = 1000
) -> GroceriesResult | ToolError:
    """Grocery stores within radius_m metres (1 to 5000, default 1000) of a point: the total
    and the nearest stores. easting and northing come from lookup_postcode."""
    # Check the radius first: the model chooses it, so it must stay sensible.
    if not 0 < radius_m <= MAX_RADIUS_M:
        return ToolError(error=f"radius_m must be between 1 and {MAX_RADIUS_M}, got {radius_m}")

    # Everything that can fail is inside "try", so this tool never crashes.
    try:
        with get_connection() as conn:
            rows = conn.execute(SQL, {"e": easting, "n": northing, "r": radius_m}).fetchall()

        # Turn the nearest rows into Store objects. The total still counts all of them.
        stores = [
            Store(store_name=name, retailer=retailer, fascia=fascia, size_band=size,
                  distance_m=distance)
            for name, retailer, fascia, size, distance in rows[:MAX_LISTED]
        ]
        return GroceriesResult(
            easting=easting, northing=northing, radius_m=radius_m,
            total=len(rows), stores=stores,
        )
    except Exception as error:  # noqa: BLE001
        # Catching every error is on purpose: a tool must never crash.
        return ToolError(error=f"Grocery lookup failed: {error}")
