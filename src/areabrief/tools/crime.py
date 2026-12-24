# Counter adds up crimes per category, BaseModel shapes the result.
from collections import Counter

from pydantic import BaseModel

# Our own helpers: the cache, the web fetcher, and the failure reply.
from areabrief.cache import get_or_fetch
from areabrief.http import get_json
from areabrief.schemas import ToolError

# The police open data API.
API = "https://data.police.uk/api"
# Most months we look at in one call (one web request per month).
MAX_MONTHS = 12
# How long saved replies last. The list of months changes monthly, so keep it a day.
# A published month's crimes do not change, so keep those for 30 days.
DATES_TTL_SECONDS = 24 * 60 * 60
MONTH_TTL_SECONDS = 30 * 24 * 60 * 60


# The whole answer the agent gets back from the tool.
class CrimeResult(BaseModel):
    lat: float
    lon: float
    months: list[str]  # the months counted, oldest first, like ["2026-08", "2026-09"]
    total: int
    by_category: dict[str, int]  # biggest category first
    source: str = "data.police.uk"
    note: str = (
        "Street-level crimes within about 1 mile of the point, as the police API defines it. "
        "Crime locations are moved to nearby points to protect privacy. "
        "England, Wales and Northern Ireland only. Not a safety rating. "
        "Greater Manchester Police does not publish its crimes here, so counts there are far too low."
    )


# Count recorded street-level crimes near a point over the latest months.
# lat and lon come from lookup_postcode. months: how many recent months (1 to 12).
def get_crime(lat: float, lon: float, months: int = 12) -> CrimeResult | ToolError:
    """Recorded crimes within about 1 mile of a point, by category, over the latest months.
    lat and lon come from lookup_postcode: copy them exactly. months: 1 to 12, default 12.
    England, Wales and Northern Ireland only."""
    # Check the inputs first: the model chooses them, so they must stay sensible.
    if not 0 < months <= MAX_MONTHS:
        return ToolError(error=f"months must be between 1 and {MAX_MONTHS}, got {months}")
    if not (49 <= lat <= 61 and -9 <= lon <= 2.5):
        return ToolError(error=f"lat/lon {lat}, {lon} is outside the UK")

    # Same rounding for the web address and the cache key, so equal points share a cache entry.
    lat_text, lon_text = f"{lat:.6f}", f"{lon:.6f}"

    # Everything that can fail is inside "try", so this tool never crashes.
    try:
        # Which months have data? The API lists them newest first.
        dates = get_or_fetch(
            "crime:dates", DATES_TTL_SECONDS, lambda: get_json(f"{API}/crimes-street-dates")
        )
        wanted = sorted(entry["date"] for entry in dates[:months])

        # One request per month, then add up the crimes per category.
        counts: Counter = Counter()
        for month in wanted:
            url = f"{API}/crimes-street/all-crime?lat={lat_text}&lng={lon_text}&date={month}"
            # shortcut: the police API answers 503 when one month has over 10,000 crimes,
            # and http.py retries that 3 times first. Upgrade: use the custom-area endpoint.
            # "url=url" pins this month's address inside the little function.
            crimes = get_or_fetch(
                f"crime:{lat_text}:{lon_text}:{month}",
                MONTH_TTL_SECONDS,
                lambda url=url: get_json(url),
            )
            counts.update(crime["category"] for crime in crimes)

        return CrimeResult(
            lat=float(lat_text),
            lon=float(lon_text),
            months=wanted,
            total=sum(counts.values()),
            by_category=dict(counts.most_common()),
        )
    except Exception as error:  # noqa: BLE001
        # Catching every error is on purpose: a tool must never crash.
        return ToolError(error=f"Crime lookup failed: {error}")
