# The exact figure check. The LLM points at one field of a tool result, like "years.2024.median".
# Code reads that field, compares the value, and writes the label the reader sees.
# Plain code, no LLM: the same answer always gets the same result.
import json
import re
from typing import Any

from areabrief.citations import CitationCheck, _as_number
from areabrief.schemas import Briefing, FieldBriefing, FieldFinding
from areabrief.toollog import ToolCall, ToolLog
from areabrief.tools.sale_prices import years_on_record
from areabrief.tools.stops import KINDS

# A postcode or the start of one: "CH1", "CH1 2", "CH1 2HU". Its digits are not figures.
PLACE = re.compile(r"\b[A-Z]{1,2}\d[A-Z\d]?(\s*\d([A-Z]{2})?)?\b", re.IGNORECASE)

# The words for each field a reader may be shown. A field that is not listed cannot be used as a fact.
POSTCODE = {"local_authority": "Council area", "easting": "Easting", "northing": "Northing",
            "lat": "Latitude", "lon": "Longitude"}
PRICES = {"median": "Median sale price", "min": "Lowest sale price", "max": "Highest sale price"}
PROPERTY = {"D": "detached", "S": "semi-detached", "T": "terraced", "F": "flats", "O": "other property"}
COLLISIONS = {"total": "Road collisions", "total_fatal_or_serious": "Fatal or serious road collisions",
              "fatal": "Fatal road collisions", "serious": "Serious road collisions", "slight": "Slight road collisions"}
STORES = {"store_name": "Grocery store", "fascia": "Grocery brand", "retailer": "Company with a grocery store"}


# Turn a nested result into one flat list of fields, like {"years.2024.median": 303500}.
# Yearly rows are named by their year. Other lists count from 1, so "stations.1" is the nearest.
def flatten(data: Any, path: str = "") -> dict[str, Any]:
    if isinstance(data, dict):
        items = data.items()
    elif isinstance(data, list):
        items = [(row["year"] if isinstance(row, dict) and "year" in row else place, row)
                 for place, row in enumerate(data, 1)]
    else:
        return {path: data}
    flat: dict[str, Any] = {}
    for name, item in items:
        flat |= flatten(item, f"{path}.{name}" if path else str(name))
    return flat


# The tool results as the writer sees them: every fact next to the exact field name to copy.
def field_evidence(log: ToolLog, nothing: str) -> str:
    if not log.calls:
        return nothing
    return "Tool results:\n" + json.dumps(
        [{"call_id": call.call_id, "tool": call.tool, "args": call.args, "fields": flatten(call.result)}
         for call in log.calls])


# Which postcode was this look-up about? Match its coordinates to an earlier postcode look-up.
def _place(call: ToolCall, log: ToolLog) -> str:
    for other in log.calls:
        if other.ok and other.tool == "lookup_postcode" and any(
            call.args.get(a) is not None and (call.args.get(a), call.args.get(b)) == (other.result.get(a), other.result.get(b))
            for a, b in (("easting", "northing"), ("lat", "lon"))
        ):
            return other.result["postcode"]
    return "the point"


# Write the label for one field: the words, the unit, and the years it covers.
# Returns None if the field is not a fact for the reader, like a note or a search setting.
def _label(call: ToolCall, field: str, log: ToolLog) -> tuple[str, str | None, set[int]] | None:
    result, parts = call.result, field.split(".")
    last = parts[-1]
    year = int(parts[1]) if parts[0] == "years" else None

    if call.tool == "lookup_postcode" and field in POSTCODE:
        return f"{POSTCODE[field]} of {result.get('postcode') or call.args['postcode']}", None, set()

    if call.tool == "get_sale_prices" and year and (last in PRICES or last == "sales"):
        kind = f", {PROPERTY.get(result['property_type'], result['property_type'])} only" if result["property_type"] else ""
        words, unit = (PRICES[last], "GBP") if last in PRICES else ("Number of sales", None)
        return f"{words} in {year}, sector {result['sector']}{kind}", unit, {year}

    if call.tool == "get_crime" and (field == "total" or parts[0] == "by_category"):
        months = result["months"]
        words = "Recorded crimes"
        if parts[0] == "by_category":
            most = " (the most common)" if last == next(iter(result["by_category"])) else ""
            words += f" of type {last}{most}"
        period = f"{months[0]} to {months[-1]}" if months else "no months"
        return (f"{words} within about 1 mile of {_place(call, log)}, {period}", None,
                {int(month[:4]) for month in months})

    if call.tool == "get_collisions" and last in COLLISIONS:
        # A total covers every year asked for that we have records of, even a year with no collisions.
        years = [year] if year else years_on_record(call.args.get("years"))[0]
        in_a_row = years == list(range(years[0], years[-1] + 1))
        period = f"{years[0]} to {years[-1]}" if len(years) > 1 and in_a_row else ", ".join(map(str, years))
        return (f"{COLLISIONS[last]} in {period} within {result['radius_m']} m of {_place(call, log)}", None, set(years))

    if call.tool == "nearest_stations" and parts[0] == "stations":
        if last == "name":
            rank = "Nearest railway station" if parts[1] == "1" else f"Number {parts[1]} nearest railway station"
            return f"{rank} to {_place(call, log)}", None, set()
        if last == "distance_m":
            name = result["stations"][int(parts[1]) - 1]["name"]
            return f"Straight-line distance from {_place(call, log)} to {name}", "m", set()

    if call.tool == "nearest_stops" and parts[0] == "stops" and last == "distance_m":
        name = result["stops"][int(parts[1]) - 1]["name"]
        return f"Straight-line distance from {_place(call, log)} to {name}, a {KINDS[result['kind']]}", "m", set()

    if call.tool == "distance_to" and field == "distance_m":
        return f"Straight-line distance from {result['postcode']} to {result['place']}", "m", set()
    if call.tool == "distance_to" and field == "place":
        return f"Place measured from {result['postcode']}", None, set()

    if call.tool == "nearby_groceries":
        if field == "total":
            return f"Grocery stores within {result['radius_m']} m of {_place(call, log)}", None, set()
        if last in STORES:
            return f"{STORES[last]} within {result['radius_m']} m of {_place(call, log)}", None, set()
        if last == "distance_m":
            name = result["stores"][int(parts[1]) - 1]["store_name"]
            return f"Straight-line distance from {_place(call, log)} to {name}", "m", set()
    return None


# Numbers must be equal (commas and "£" ignored). Text must match, ignoring case.
def _same(value: Any, real: Any) -> bool:
    number = _as_number(value)
    if number is not None:
        return number == _as_number(real)
    return isinstance(real, str) and str(value).strip().lower() == real.strip().lower()


# Check one finding. Returns why it failed, or the finding with code's own label on it.
def _check(finding: FieldFinding, log: ToolLog) -> str | FieldFinding:
    call = log.get(finding.call_id)
    if call is None:
        return "unknown call_id"
    if not call.ok:
        return "cited call returned an error"
    fields = flatten(call.result)
    if finding.field not in fields:
        return f"there is no field {finding.field}"
    real = fields[finding.field]
    # A crime type may be given by its name instead of its count. The count is what gets shown.
    group, _, name = finding.field.partition(".")
    named = group == "by_category" and str(finding.value).strip().lower() == name
    if not (named or _same(finding.value, real)):
        return f"{finding.field} is {real}, not {finding.value}"
    label = _label(call, finding.field, log)
    if label is None:
        return f"{finding.field} is not a fact for the reader"
    claim, unit, years = label
    if group == "by_category" and "most common" in finding.claim.lower() and "most common" not in claim:
        return f"{name} is not the most common type"
    if finding.unit in ("GBP", "£") and unit != "GBP":
        return f"{finding.field} is not a price"
    # The model's own words must agree with the field about the year, or it misread the data.
    said = {int(text) for text in re.findall(r"\b20\d\d\b", finding.claim)}
    if years and said and (not said <= years or (len(said) == 1 and len(years) > 1)):
        return f"the claim says {sorted(said)} but {finding.field} covers {sorted(years)}"
    return finding.model_copy(update={"claim": claim, "value": real, "unit": unit, "source": call.result.get("source", call.tool)})


# Check every finding. Returns the checks, and the briefing with proven findings relabelled by code.
def check_fields(briefing: FieldBriefing, log: ToolLog) -> tuple[list[CitationCheck], FieldBriefing]:
    checks, findings = [], []
    for finding in briefing.findings:
        found = _check(finding, log)
        failed = isinstance(found, str)
        # The same field given twice is shown once.
        if found in findings:
            continue
        findings.append(finding if failed else found)
        checks.append(CitationCheck(claim=findings[-1].claim, call_id=finding.call_id, passed=not failed,
                                    reason=found if failed else None))
    return checks, briefing.model_copy(update={"findings": findings})


# Every number written in a text, leaving postcodes out. "250k" gives 250.
# shortcut: a number spelled out in words, like "twelve", is not seen.
def _numbers(text: str) -> set[float]:
    return {float(number.replace(",", "")) for number in re.findall(r"\d[\d,]*(?:\.\d+)?", PLACE.sub(" ", text))}


# The words around a number that make it the user's own: a limit, a budget, a rent, a distance or a period.
OWN_BEFORE = re.compile(
    r"(\b(under|below|over|above|within|than|least|most|up to|between|maximum|max|minimum|min|budget( is| of|:)?"
    r"|rent( is| of|:)?|pay|spend|afford|number|last|latest|nearest|closest)|^\s*)\s*£?$", re.IGNORECASE)
OWN_AFTER = re.compile(
    r"\s*-?(k?m|metres?|meters?|kilometres?|miles?|months?|years?|bed(room)?s?|pcm|pw|(a|per) (month|week)|monthly"
    r"|budget|or (more|less|fewer|under|over))\b", re.IGNORECASE)


# The numbers in the question that an answer may repeat: years, and the user's own limits and settings.
# Any other number is a claim about a place, like "the median is £90,000", and only a look-up can prove it.
# shortcut: this reads nearby words, so a claim written as a limit, like "the median is under £90,000", gets through.
def _own_numbers(question: str) -> set[float]:
    own = set()
    for line in PLACE.sub(" ", question).splitlines():
        for found in re.finditer(r"\d+(?:,\d{3})*(?:\.\d+)?", line):
            before, after = line[:found.start()], line[found.end():]
            if re.fullmatch(r"20\d\d", found[0]) or OWN_BEFORE.search(before) or OWN_AFTER.match(after):
                own |= _numbers(found[0])
    return own


# Numbers anywhere in the text that nothing proves. Allowed: proven findings and their labels,
# the user's own numbers, the look-up settings (like 12 months), and failed calls (like "status 429").
# shortcut: this checks numbers, not meaning. Two proven figures swapped between places are not caught.
def unproven_numbers(question: str, briefing: Briefing, checks: list[CitationCheck], log: ToolLog) -> list[float]:
    proven = [finding for finding, check in zip(briefing.findings, checks, strict=True) if check.passed]
    known = _own_numbers(question)
    known |= _numbers(json.dumps([[call.args, None if call.ok else call.result] for call in log.calls]))
    for finding in proven:
        known |= _numbers(f"{finding.claim} | {finding.value}")
    # Distances may be written in kilometres.
    metres = [float(finding.value) for finding in proven if finding.unit == "m"]
    metres += [call.result["radius_m"] for call in log.calls if call.ok and "radius_m" in call.result]
    known |= {value for m in metres for value in (float(m), m / 1000)}
    # The default number of months is not in the settings, so take it from the result.
    known |= {float(len(call.result["months"])) for call in log.calls if call.ok and "months" in call.result}
    texts = [briefing.summary, *briefing.caveats, briefing.clarification or "", briefing.refusal_reason or ""]
    return sorted(_numbers(" ".join(texts)) - known)
