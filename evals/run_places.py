"""Measure how good the pins are for homes whose advert gives no full postcode.

It takes known addresses from our table of streets, hides each house number, and lets the code find the house again.
Letting agents often give only the street, or the name of a block of flats, and the first half of the postcode. So it also takes
known streets and blocks, and gives the code just that.
The error is the distance between the postcode it finds and the right one. The old way, with the map search only, gets some
of the same addresses.

Run: uv run --env-file .env python evals/run_places.py
"""

import json
import os
import random
from datetime import date
from math import hypot
from pathlib import Path

from run_eval import EVALS, code_version

from areabrief import whereabouts
from areabrief.db import get_connection
from areabrief.tools.postcode import PostcodeResult

# run_eval answers every look-up from saved files. Here the real services are needed.
os.environ.pop("REPLAY_DIR", None)

# places_v2 also has streets without a house number, and blocks of flats. The part with house numbers has the same rules.
SYSTEM = "places_v2"
# The rules in the code were chosen on other addresses, drawn with other seeds.
SEED = 2027
TOWNS = ["Chester", "Salford", "Manchester", "Leeds", "Sheffield", "Nottingham", "Liverpool", "Cardiff", "Bristol", "Newcastle upon Tyne",
         "Lincoln", "York", "Leicester", "Coventry", "Birmingham", "Southampton", "Brighton", "Exeter", "Durham", "Norwich"]
EACH = 50  # addresses in each town
OLD_EACH = 10  # of those, how many also go the old way. The map search is a free service, and it needs a pause between questions
STREETS_EACH, BLOCKS_EACH = 40, 10
CLOSE_M = [100, 250, 1000]

all_parts = whereabouts.parts_of


# Known addresses in a town: the street, the house number, the postcode and its place. Not further away than a home may be.
def addresses(town: str, centre: PostcodeResult) -> list[tuple]:
    far = whereabouts.MOST_KM * 1000
    with get_connection() as conn:
        rows = conn.execute("SELECT street, unnest(numbers), postcode, easting, northing FROM street_numbers WHERE town = %s"
                            " AND easting BETWEEN %s AND %s AND northing BETWEEN %s AND %s ORDER BY 1, 2, 3",
                            (town.upper(), centre.easting - far, centre.easting + far, centre.northing - far, centre.northing + far)).fetchall()
    return random.Random(f"{SEED} {town}").sample(rows, EACH)


# Known streets and blocks of flats in a town, one postcode of each: the name, the postcode and its place.
def streets(town: str, centre: PostcodeResult, blocks: bool, how_many: int) -> list[tuple]:
    far = whereabouts.MOST_KM * 1000
    with get_connection() as conn:
        rows = conn.execute("SELECT street, postcode, easting, northing FROM street_numbers WHERE town = %s AND (numbers = '{}') = %s"
                            " AND easting BETWEEN %s AND %s AND northing BETWEEN %s AND %s ORDER BY 1, 2",
                            (town.upper(), blocks, centre.easting - far, centre.easting + far, centre.northing - far, centre.northing + far)).fetchall()
    return random.Random(f"{SEED} {town} {'blocks' if blocks else 'streets'}").sample(rows, min(how_many, len(rows)))


# The table without one house, so only its neighbours can tell where it is.
def without(number: int, postcode: str):
    def parts_of(*asked) -> list[whereabouts.Part]:
        parts = [part._replace(numbers=[one for one in part.numbers if one != number]) if part.postcode == postcode else part for part in all_parts(*asked)]
        return [part for part in parts if part.numbers]
    return parts_of


# The way the site does it: the number first, and the map search only for a street that is not in the table.
def new_way(address: str, centre: PostcodeResult, town: str) -> PostcodeResult | None:
    found = whereabouts.find_house(address, centre, town)
    return found[0] if found else old_way(address, centre, town)


def old_way(address: str, centre: PostcodeResult, town: str) -> PostcodeResult | None:
    return whereabouts.find_place(address, town, near=centre)


# How far a found place is from the right one. None if nothing was found.
def off(found: PostcodeResult | None, postcode: str, easting: int, northing: int) -> dict | None:
    return found and {"postcode": found.postcode, "right": found.postcode == postcode,
                      "metres": round(hypot(found.easting - easting, found.northing - northing))}


def summary(records: list[dict], way: str) -> dict:
    asked = [one[way] for one in records if way in one]
    found = [one for one in asked if one]
    return {"asked": len(asked), "with_a_pin": round(len(found) / len(asked), 3), "right_postcode": round(sum(one["right"] for one in found) / len(found), 3),
            **{f"within_{metres}_m": round(sum(one["metres"] <= metres for one in found) / len(found), 3) for metres in CLOSE_M},
            "worst_m": max(one["metres"] for one in found)}


def main() -> None:
    records, by_name = [], []
    for town in TOWNS:
        centre = whereabouts.centre_of(town)
        for number, (street, house, *truth) in enumerate(addresses(town, centre)):
            whereabouts.parts_of, address = without(house, truth[0]), f"{house} {street.title()}"
            record = {"town": town, "postcode": truth[0], "new": off(new_way(address, centre, town), *truth)}
            if number < OLD_EACH:
                record["old"] = off(old_way(address, centre, town), *truth)
            records.append(record)
        whereabouts.parts_of = all_parts
        for blocks, how_many in ((False, STREETS_EACH), (True, BLOCKS_EACH)):
            for name, *truth in streets(town, centre, blocks, how_many):
                found = whereabouts.find_street(f"{name.title()}, {town}", truth[0].split()[0], centre)
                by_name.append({"town": town, "postcode": truth[0], "block" if blocks else "street": off(found and found[0], *truth)})
        print(town, "done")
    both = [one for one in records if "old" in one]
    saved = {"meta": {"system": SYSTEM, "commit": code_version(), "date": date.today().isoformat(), "seed": SEED, "each_town": EACH},
             "summary": {"new": summary(records, "new"), "same_addresses": {way: summary(both, way) for way in ("new", "old")},
                         "street_only": summary(by_name, "street"), "block_only": summary(by_name, "block")}, "records": records + by_name}
    Path(EVALS / "results" / f"{SYSTEM}.json").write_text(json.dumps(saved, indent=1) + "\n")
    print(json.dumps(saved["summary"], indent=2))


if __name__ == "__main__":
    main()
