"""Search real rooms in university towns, and count what comes back: the towns with the most universities, and others drawn at random.

There are no right answers here, because adverts change every day. This measures how often there is something to show, how
sure the pins are, and how long one search takes when nothing is saved yet.

Run: uv run --env-file .env python evals/run_towns.py
"""

import csv
import json
import os
import random
import statistics
import time
from collections import Counter
from datetime import date
from pathlib import Path

import redis
from run_eval import EVALS, code_version

from areabrief import adverts, whereabouts
from areabrief.graph.plan import Rule, Slots
from areabrief.llm import get_llm

# run_eval answers every look-up from saved files. Here the real services are needed.
os.environ.pop("REPLAY_DIR", None)

# towns_v1 counted a brochure from 2015 as rooms in Cambridge. towns_v2 skips old brochures, and reads all rows of a table.
SYSTEM = "towns_v2"
SEED = 2027
LARGEST = 12  # the towns with the most universities and campuses on our list
AT_RANDOM = 13  # drawn from all the others
# What a student could ask for. The university of the town is added to it.
NEEDS = [("rent", "Rent", 900, "£ a month"), ("place", "Distance to the nearest railway station", 1000, "metres"),
         ("place", "Distance to the nearest grocery store", 1000, "metres")]
TO_UNIVERSITY = 3000
# Dollars for one token of gpt-6-luna, in and out.
PRICE = {"input_tokens": 0.10 / 1e6, "output_tokens": 0.50 / 1e6}


# The towns: a group, a name, and the first university of that town on our list.
def drawn() -> list[tuple[str, str, str]]:
    with (Path(whereabouts.__file__).parent / "universities.csv").open(newline="") as file:
        rows = list(csv.DictReader(file))
    largest = [town for town, _ in Counter(row["town"] for row in rows).most_common(LARGEST)]
    others = random.Random(SEED).sample(sorted({row["town"] for row in rows} - set(largest)), AT_RANDOM)
    first = {row["town"]: row["name"] for row in reversed(rows)}
    return [(group, town, first[town]) for group, towns in (("largest", largest), ("random", others)) for town in towns]


# An empty cache of our own, next to the real one, so every search starts from nothing.
def empty_cache() -> None:
    os.environ["REDIS_URL"] = os.environ["REDIS_URL"].rstrip("/").removesuffix("/0") + "/15"
    redis.Redis.from_url(os.environ["REDIS_URL"]).flushdb()


# Count the tokens of every page the AI reads.
def count_tokens() -> Counter:
    used, copy_page = Counter(), adverts.copy_page

    def counted(*asked):
        homes, usage = copy_page(*asked)
        used.update(usage)
        return homes, usage

    adverts.copy_page = counted
    return used


def one_town(group: str, town: str, university: str) -> dict:
    rules = [Rule(about=about, measure=measure, compare="at most", limit=limit, unit=unit) for about, measure, limit, unit in NEEDS]
    rules.append(Rule(about="place", measure=f"Distance to {university}", compare="at most", limit=TO_UNIVERSITY, unit="metres"))
    record, llm, start = {"group": group, "town": town, "university": university}, get_llm(max_retries=1), time.perf_counter()
    try:
        found = adverts.find_homes(llm, Slots(where=town, about_you=["Student"], rules=rules))
    except RuntimeError as error:
        return record | {"seconds": round(time.perf_counter() - start, 1), "error": str(error)}
    record |= {"seconds": round(time.perf_counter() - start, 1), "shown": len(found.homes), "fitting": found.fitting}

    # Every building in the town, also those that do not fit. All of this is saved by now, so it costs nothing more.
    read, sites = adverts.read_adverts(llm, town)
    centre, buildings = whereabouts.centre_of(town), []
    for building in dict.fromkeys(one.building for one in read):
        rooms = [one for one in read if one.building == building]
        at, exact = adverts.where_is(building, read, town, centre)
        if whereabouts.km_between(at, centre) <= whereabouts.MOST_KM if at else any(one.in_town for one in rooms):
            buildings.append({"name": rooms[0].home.building, "site": building[0], "postcode": at.postcode if at else "",
                              "pin": "exact" if exact else "close" if at else "none", "rooms": len(rooms)})
    return record | {"sites": sites, "buildings": buildings}


def summary(records: list[dict]) -> dict:
    buildings = [one for record in records for one in record.get("buildings", [])]
    pins, seconds = Counter(one["pin"] for one in buildings), [record["seconds"] for record in records]
    return {"towns": len(records), "failed": sum("error" in one for one in records), "with_rooms": sum(bool(one.get("buildings")) for one in records),
            "with_a_home_that_fits": sum(one.get("fitting", 0) > 0 for one in records), "buildings": len(buildings),
            "rooms": sum(one["rooms"] for one in buildings), "pins": dict(pins),
            "seconds": {"middle": statistics.median(seconds), "slowest": max(seconds)}}


def main() -> None:
    empty_cache()
    used, records = count_tokens(), []
    for one in drawn():
        records.append(one_town(*one))
        print(f"{one[1]}: {len(records[-1].get('buildings', []))} buildings in {records[-1]['seconds']} s", records[-1].get("error", ""), flush=True)
    saved = {"meta": {"system": SYSTEM, "commit": code_version(), "date": date.today().isoformat(), "seed": SEED, "needs": NEEDS, "to_university_m": TO_UNIVERSITY},
             "summary": {group: summary([one for one in records if one["group"] == group]) for group in ("largest", "random")}
             | {"cost_usd": round(sum(used[kind] * price for kind, price in PRICE.items()), 4)}, "records": records}
    Path(EVALS / "results" / f"{SYSTEM}.json").write_text(json.dumps(saved, indent=1, ensure_ascii=False) + "\n")
    print(json.dumps(saved["summary"], indent=2))


if __name__ == "__main__":
    main()
