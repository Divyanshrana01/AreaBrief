# quote makes a postcode safe for a URL, for example the space becomes %20.
from urllib.parse import quote

from pydantic import BaseModel

# Our own tools: get_json fetches the web page, ToolError is the failure reply.
from areabrief.http import get_json
from areabrief.schemas import ToolError


# This is what the tool returns on success.
# It uses our names, not the raw names from the API.
class PostcodeResult(BaseModel):
    postcode: str
    easting: int
    northing: int
    lat: float
    lon: float
    local_authority: str
    source: str = "postcodes.io"


# Turn a postcode into a location, or return a ToolError if anything goes wrong.
def lookup_postcode(postcode: str) -> PostcodeResult | ToolError:
    # Build the web address. safe="" also encodes "/", so input cannot change the path.
    url = f"https://api.postcodes.io/postcodes/{quote(postcode, safe='')}"

    # Everything that can fail is inside "try", so this tool never crashes.
    # That includes a 404, a timeout, and missing fields in the reply.
    try:
        data = get_json(url)["result"]
        # Copy the fields we need, renaming them to our own names.
        return PostcodeResult(
            postcode=data["postcode"],
            easting=data["eastings"],
            northing=data["northings"],
            lat=data["latitude"],
            lon=data["longitude"],
            local_authority=data["admin_district"],
        )
    except Exception as error:  # noqa: BLE001
        # Catching every error is on purpose: a tool must never crash.
        # Hand back a clear message the model can read and react to.
        return ToolError(error=f"Failed to look up postcode {postcode}: {error}")
