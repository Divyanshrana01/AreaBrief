# BaseModel shapes the result, get_connection opens Postgres, ToolError is the failure reply.
from pydantic import BaseModel

from areabrief.db import get_connection
from areabrief.schemas import ToolError
from areabrief.tools.sale_prices import years_on_record

# Largest search radius we allow, in metres. Keeps every query small and quick.
MAX_RADIUS_M = 5000


# Collision counts for one year, split by how serious they were.
class YearCollisions(BaseModel):
    year: int
    fatal: int
    serious: int
    slight: int
    total: int


# The whole answer the agent gets back from the tool.
class CollisionsResult(BaseModel):
    easting: int
    northing: int
    radius_m: int
    years: list[YearCollisions]  # an empty list means no collisions were found
    # Sums over all the years above, so the LLM never has to add numbers up itself.
    total: int
    total_fatal_or_serious: int
    source: str = "DfT STATS19 road collisions"
    note: str = (
        "Distance is straight-line, not travel distance. "
        "Counts are recorded injury collisions, not a safety rating."
    )


# One query. First a cheap square box around the point (uses the index),
# then the exact circle check, which cuts off the corners of the box.
# Values go in as %(name)s parameters, never pasted into the text.
SQL = """
SELECT
    collision_year AS year,
    count(*) FILTER (WHERE severity = 1) AS fatal,
    count(*) FILTER (WHERE severity = 2) AS serious,
    count(*) FILTER (WHERE severity = 3) AS slight,
    count(*) AS total
FROM collisions
WHERE easting  BETWEEN %(e)s - %(r)s AND %(e)s + %(r)s
  AND northing BETWEEN %(n)s - %(r)s AND %(n)s + %(r)s
  AND (easting - %(e)s)::bigint ^ 2 + (northing - %(n)s)::bigint ^ 2 <= %(r)s::bigint ^ 2
  AND collision_year = ANY(%(years)s)
GROUP BY 1
ORDER BY 1
"""


# Count road collisions within radius_m metres (straight-line) of a point.
# easting and northing come from lookup_postcode. years: default is every loaded year.
def get_collisions(
    easting: int,
    northing: int,
    radius_m: int = 1000,
    years: list[int] | None = None,
) -> CollisionsResult | ToolError:
    """Road collisions within radius_m metres (1 to 5000, default 1000) of a point, per year
    and as totals. easting and northing come from lookup_postcode. years: any of 2021 to 2025,
    default all."""
    # Check the radius first: the model chooses it, so it must stay sensible.
    if not 0 < radius_m <= MAX_RADIUS_M:
        return ToolError(error=f"radius_m must be between 1 and {MAX_RADIUS_M}, got {radius_m}")

    # Everything that can fail is inside "try", so this tool never crashes.
    try:
        # Our records of sales and collisions cover the same years.
        years, missing = years_on_record(years)
        if not years:
            return ToolError(error=missing)
        with get_connection() as conn:
            rows = conn.execute(
                SQL, {"e": easting, "n": northing, "r": radius_m, "years": years}
            ).fetchall()

        # Turn each database row into a YearCollisions.
        stats = [
            YearCollisions(year=year, fatal=fatal, serious=serious, slight=slight, total=total)
            for year, fatal, serious, slight, total in rows
        ]
        result = CollisionsResult(
            easting=easting, northing=northing, radius_m=radius_m, years=stats,
            total=sum(year.total for year in stats),
            total_fatal_or_serious=sum(year.fatal + year.serious for year in stats),
        )
        result.note = f"{missing} {result.note}".strip()
        return result
    except Exception as error:  # noqa: BLE001
        # Catching every error is on purpose: a tool must never crash.
        return ToolError(error=f"Collision lookup failed: {error}")
