# re finds text by its shape, BaseModel shapes the result, get_connection opens Postgres, ToolError is the failure reply.
import re

from pydantic import BaseModel

from areabrief.db import get_connection
from areabrief.schemas import ToolError

# The years we loaded. Used when the caller gives no years.
ALL_YEARS = [2021, 2022, 2023, 2024, 2025]

# Postcode areas in Scotland and Northern Ireland, where this data has no sales.
# shortcut: DG and TD cross the border and do have some sales, so an empty result there is not explained.
OUTSIDE = re.compile(r"(AB|DD|EH|FK|G|HS|IV|KA|KW|KY|ML|PA|PH|ZE|BT)\d")


# A year that we have no records of would look like a year without any sales or crashes.
# So this gives the asked years that we do have, and a sentence about the others, which is empty if none is missing.
def years_on_record(asked: list[int] | None) -> tuple[list[int], str]:
    asked = {int(year) for year in asked or ALL_YEARS}
    missing = sorted(asked - {*ALL_YEARS})
    note = (f"We have no records for {', '.join(map(str, missing[:5]))}. "
            f"Our records are for {ALL_YEARS[0]} to {ALL_YEARS[-1]}.") if missing else ""
    return [year for year in ALL_YEARS if year in asked], note


# Yearly stats for one postcode sector.
# Every row comes from at least one sale, so no value is ever empty.
class YearStats(BaseModel):
    year: int
    sales: int
    median: int
    min: int
    max: int


# The whole answer the agent gets back from the tool.
class SalePricesResult(BaseModel):
    sector: str
    years: list[YearStats]  # an empty list means no sales were found
    property_type: str | None  # None means all property types
    source: str = "HM Land Registry Price Paid"
    note: str = (
        "Standard market sales only (category A). "
        "Medians from small numbers of sales can be noisy."
    )


# One query for all years. Values go in as %(name)s parameters,
# never pasted into the text, so user input cannot change the SQL.
SQL = """
SELECT
    extract(year FROM transfer_date)::int AS year,
    count(*) AS sales,
    round(percentile_cont(0.5) WITHIN GROUP (ORDER BY price))::int AS median,
    min(price) AS min,
    max(price) AS max
FROM price_paid
WHERE postcode_sector = %(sector)s
  AND ppd_category = 'A'
  AND extract(year FROM transfer_date) = ANY(%(years)s)
  AND (%(ptype)s::text IS NULL OR property_type = %(ptype)s)
GROUP BY 1
ORDER BY 1
"""


# Return yearly sale price stats for a postcode sector, like "CH1 2".
# years: which years to include (default: all loaded years).
# property_type: D detached, S semi, T terraced, F flat, O other (default: all).
def get_sale_prices(
    postcode_sector: str,
    years: list[int] | None = None,
    property_type: str | None = None,
) -> SalePricesResult | ToolError:
    """House sale prices per year (count, median, min, max) for a postcode sector.
    postcode_sector is the postcode without its last two letters: "CH1 2HU" is sector "CH1 2".
    years: any of 2021 to 2025, default all. property_type: D detached, S semi, T terraced,
    F flat, O other, default all. England and Wales only."""
    # Tidy the input, so "ch1 2 " still matches "CH1 2" in the table.
    sector = postcode_sector.strip().upper()
    if property_type is not None:
        property_type = property_type.strip().upper()

    # Everything that can fail is inside "try", so this tool never crashes.
    try:
        years, missing = years_on_record(years)
        if not years:
            return ToolError(error=missing)
        with get_connection() as conn:
            rows = conn.execute(
                SQL, {"sector": sector, "years": years, "ptype": property_type}
            ).fetchall()

        # Turn each database row into a YearStats.
        stats = [
            YearStats(year=year, sales=sales, median=median, min=low, max=high)
            for year, sales, median, low, high in rows
        ]
        result = SalePricesResult(sector=sector, years=stats, property_type=property_type)
        # Say why it is empty, or the reader may think there were simply no sales.
        if not stats and OUTSIDE.match(sector):
            result.note = ("We do not have this data: it covers England and Wales only. "
                           "It does not cover Scotland or Northern Ireland.")
        result.note = f"{missing} {result.note}".strip()
        return result
    except Exception as error:  # noqa: BLE001
        # Catching every error is on purpose: a tool must never crash.
        return ToolError(error=f"Sale price lookup failed for {postcode_sector}: {error}")
