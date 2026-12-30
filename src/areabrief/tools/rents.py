# Average private rents for a council area, from the Office for National Statistics.
# The chat uses this directly. The agent that answers questions does not have it, because its tests were
# written for six tools, and one of them checks that it says it has no rents.
from pydantic import BaseModel

from areabrief.db import get_connection
from areabrief.schemas import ToolError

SIZES = {1: "one_bed", 2: "two_bed", 3: "three_bed", 4: "four_bed"}


# Rents are pounds a month. A size with too little data is empty.
class RentsResult(BaseModel):
    area: str
    month: str  # like "November 2026"
    any_size: int | None
    one_bed: int | None
    two_bed: int | None
    three_bed: int | None
    four_bed: int | None  # four or more
    year_change: float | None  # in percent
    source: str = "Office for National Statistics, Price Index of Private Rents"


# Return the average rents for a council area, like "Cheshire West and Chester".
def get_average_rents(area: str) -> RentsResult | ToolError:
    """Official average private rents in pounds a month for a whole council area, by number of bedrooms, and the change in a
    year in percent. area is the full name of the council, like "Cheshire West and Chester"."""
    try:
        with get_connection() as conn:
            row = conn.execute("SELECT area, month, any_size, one_bed, two_bed, three_bed, four_bed, year_change "
                               "FROM average_rents WHERE lower(area) = lower(%s)", (area.strip(),)).fetchone()
        if not row:
            return ToolError(error=f"No average rents for {area}")
        return RentsResult(**dict(zip(RentsResult.model_fields, (row[0], f"{row[1]:%B %Y}", *row[2:]), strict=False)))
    except Exception as error:  # noqa: BLE001
        # Catching every error is on purpose: a tool must never crash.
        return ToolError(error=f"Average rent lookup failed for {area}: {error}")


# The figure in one short line, written by code, so it cannot be wrong. It names the area, because it is not for one postcode.
def rents_in_words(rents: RentsResult, bedrooms: int | None = None) -> str:
    rent = getattr(rents, SIZES[bedrooms]) if bedrooms in SIZES else None
    size = f", {bedrooms}{' or more' if bedrooms == 4 else ''} bedroom{'s' if bedrooms > 1 else ''}" if rent else ""
    return f"Official average for all of {rents.area}{size}: £{rent or rents.any_size:,} a month (Office for National Statistics, {rents.month})."
