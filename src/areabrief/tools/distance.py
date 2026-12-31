# Measures how far a postcode is from a place that a question names: a university, or the nearest bus or tram stop.
# Code asks for it. The AI that picks the other look-ups is not told about it, because its test questions were written without it.
import re

from pydantic import BaseModel

from areabrief.schemas import ToolError
from areabrief.tools.postcode import lookup_postcode
from areabrief.tools.stops import KINDS, nearest_stops
from areabrief.whereabouts import to_university, universities_in

# How people ask for each kind of stop.
STOPS = {"bus": r"\bbus stops?\b", "tram": r"\b(trams?|metro|tube|underground|subway)\b"}


# The whole answer.
class DistanceResult(BaseModel):
    postcode: str
    place: str  # what it was measured to, like "University of Chester, CH1 4BJ"
    distance_m: int
    source: str
    note: str = "Distance is straight-line, not walking or travel distance."


# The places in a question that can be measured here, in the words that distance_to understands.
def places_in(question: str) -> list[str]:
    return [*universities_in(question), *(f"nearest {KINDS[kind]}" for kind, words in STOPS.items() if re.search(words, question, re.IGNORECASE))]


def distance_to(postcode: str, place: str) -> DistanceResult | ToolError:
    """Straight-line distance in metres from a full postcode to a university by its full name, to the "nearest bus stop",
    or to the "nearest tram or underground stop"."""
    at = lookup_postcode(postcode)
    if isinstance(at, ToolError):
        return at
    kind = next((kind for kind, words in KINDS.items() if place == f"nearest {words}"), None)
    if kind is None:
        # Without a figure, the first part says why.
        label, *figure = to_university(f"Distance to {place}", at.easting, at.northing)
        return DistanceResult(postcode=at.postcode, place=label, distance_m=figure[0], source=figure[1]) if figure else ToolError(error=label)
    found = nearest_stops(at.easting, at.northing, kind)
    if isinstance(found, ToolError):
        return found
    if not found.stops:
        return ToolError(error=f"There is no {KINDS[kind]} within 5 km of {at.postcode}.")
    return DistanceResult(postcode=at.postcode, place=f"{found.stops[0].name}, the {place}", distance_m=found.stops[0].distance_m, source=found.source)
