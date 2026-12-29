# Works out the right answer for every home and need in the team test and writes evals/gold/gold_team.json.
# Like the other gold files, it uses its own SQL and counting, never the tools' code and never an AI.
# Run: uv run --env-file .env python evals/gold/build_gold_team.py
import json
import re

from build_gold import DISTANCE, GOLD, collisions, crime, place, prices, query, stations
from build_gold_v2 import shops

TASKS = GOLD.parent / "team_tasks.json"
KINDS = {"flats": "F", "terraced": "T", "semi-detached": "S", "detached": "D"}
# The police force there publishes almost no crimes, so a count would be false.
NO_CRIME_DATA = ("M", "OL", "BL", "SK", "WN")


# The years in a need, like "2023 to 2025" or "2024 and 2025".
def years_in(text: str) -> list[int]:
    found = [int(year) for year in re.findall(r"\b20\d\d\b", text)]
    return list(range(found[0], found[-1] + 1))


# The figure for one need at one home, or None if there is no such data.
def figure(rule: dict, home: dict, inject: dict | None) -> float | None:
    if rule["about"] != "place":
        return home[rule["about"]]
    code, text = home["postcode"], rule["measure"]
    try:
        spot = place(code)
    except (FileNotFoundError, TypeError):
        return None  # this postcode does not exist
    numbers = [int(number) for number in re.findall(r"\b\d+\b", text)]
    kind = ("nearest_stations" if "railway station" in text else "nearby_groceries" if "grocery" in text else
            "get_sale_prices" if "sale price" in text else "get_crime" if "crimes" in text else "get_collisions")
    # A look-up that is broken on purpose gives no figure at this home.
    if inject and inject["tool"] == kind and inject["failure"] in ("timeout", "429") and (
            "only" not in inject or inject["only"]["easting"] == str(spot["e"])):
        return None
    if kind == "nearest_stations":
        return stations(code, 1)[0]["distance_m"]
    if kind == "nearby_groceries":
        if "Number" in text:
            return shops(code, numbers[0])
        return query(f"SELECT min(round({DISTANCE}))::int FROM grocery_stores", spot)[0][0]
    if kind == "get_sale_prices":
        wanted = next((letter for name, letter in KINDS.items() if re.search(rf"\b(?<!-){name}\b", text)), None)
        [year] = years_in(text)
        return prices(code, [year], wanted).get(str(year), {}).get("median")
    if kind == "get_crime":
        return None if re.match(r"[A-Z]+", code)[0] in NO_CRIME_DATA else crime(code, numbers[0])["total"]
    found = collisions(code, numbers[0], years_in(text))
    return found["fatal_or_serious" if text.startswith("Fatal") else "total"]


def meets(value: float, rule: dict) -> bool:
    limit = rule["limit"]
    return {"at most": value <= limit, "under": value < limit, "at least": value >= limit, "over": value > limit}[rule["compare"]]


# One home misses if any figure misses. Otherwise one missing figure is enough to be unsure.
def build(tasks: list[dict]) -> dict:
    gold = {}
    for task in tasks:
        homes = {}
        for home in task["listings"]:
            values = [figure(rule, home, task["inject"]) for rule in task["rules"]]
            known = [meets(value, rule) for value, rule in zip(values, task["rules"], strict=True) if value is not None]
            homes[home["postcode"]] = {"figures": values,
                                       "result": "misses" if not all(known) else "not sure" if None in values else "fits"}
        gold[task["id"]] = homes
    return gold


if __name__ == "__main__":
    (GOLD / "gold_team.json").write_text(json.dumps(build(json.loads(TASKS.read_text())), indent=1) + "\n")
    print("wrote gold_team.json")
