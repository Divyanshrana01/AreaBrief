# Works out the correct answer for each eval task and writes evals/gold/gold.json.
# It has its own SQL and counting, not the tools' code, so a bug in a tool cannot hide here.
# Run: uv run --env-file .env python evals/gold/build_gold.py
import gzip
import json
from collections import Counter
from pathlib import Path

from areabrief.db import get_connection
from areabrief.http import fixture_path

GOLD = Path(__file__).parent
FIXTURES = GOLD.parent / "fixtures"
POLICE = "https://data.police.uk/api"
ALL_YEARS = [2021, 2022, 2023, 2024, 2025]

# Straight-line distance in metres from the point to a row.
DISTANCE = "sqrt(power(easting - %(e)s, 2) + power(northing - %(n)s, 2))"


# Read one recorded reply.
def saved(url: str):
    return json.loads(gzip.decompress(fixture_path(url, str(FIXTURES)).read_bytes()))["body"]


# The location of a postcode, from the recorded postcodes.io reply.
def place(postcode: str) -> dict:
    result = saved(f"https://api.postcodes.io/postcodes/{postcode}")["result"]
    return {"e": result["eastings"], "n": result["northings"],
            "lat": result["latitude"], "lon": result["longitude"]}


# The sector is everything up to the first digit after the space: "CH1 2HU" -> "CH1 2".
def sector(postcode: str) -> str:
    return postcode[:-2]


def query(sql: str, values: dict) -> list:
    with get_connection() as conn:
        return conn.execute(sql, values).fetchall()


# Sale price figures per year for the postcode's sector (standard sales only).
# kind: D detached, S semi, T terraced, F flat. None means all of them.
def prices(postcode: str, years: list[int], kind: str | None = None) -> dict:
    rows = query(
        """SELECT extract(year FROM transfer_date)::int, count(*),
                  round(percentile_cont(0.5) WITHIN GROUP (ORDER BY price))::int,
                  min(price), max(price)
           FROM price_paid
           WHERE postcode_sector = %(s)s AND ppd_category = 'A'
             AND extract(year FROM transfer_date) = ANY(%(y)s)
             AND (%(k)s::text IS NULL OR property_type = %(k)s)
           GROUP BY 1 ORDER BY 1""",
        {"s": sector(postcode), "y": years, "k": kind},
    )
    return {str(y): {"sales": c, "median": m, "min": lo, "max": hi} for y, c, m, lo, hi in rows}


# Collisions per year inside the circle, plus how many were fatal or serious.
def collisions(postcode: str, radius: int, years: list[int]) -> dict:
    rows = query(
        f"""SELECT collision_year, count(*), count(*) FILTER (WHERE severity IN (1, 2))
            FROM collisions
            WHERE {DISTANCE} <= %(r)s AND collision_year = ANY(%(y)s)
            GROUP BY 1 ORDER BY 1""",
        {**place(postcode), "r": radius, "y": years},
    )
    return {
        "total": sum(total for _, total, _ in rows),
        "fatal_or_serious": sum(bad for _, _, bad in rows),
        "by_year": {str(year): total for year, total, _ in rows},
    }


def stations(postcode: str, n: int = 3) -> list:
    rows = query(
        f"SELECT name, round({DISTANCE})::int AS d FROM rail_stations ORDER BY d, name LIMIT %(limit)s",
        {**place(postcode), "limit": n},
    )
    return [{"name": name, "distance_m": d} for name, d in rows]


def groceries(postcode: str, radius: int = 1000) -> dict:
    rows = query(
        f"""SELECT retailer, store_name FROM grocery_stores
            WHERE round({DISTANCE}) <= %(r)s ORDER BY round({DISTANCE}), store_name""",
        {**place(postcode), "r": radius},
    )
    return {"total": len(rows), "nearest": rows[0][1],
            "retailers": sorted({retailer for retailer, _ in rows})}


# Crimes near the postcode over the latest months, counted from the recorded replies.
def crime(postcode: str, months: int = 12) -> dict:
    where = place(postcode)
    dates = saved(f"{POLICE}/crimes-street-dates")
    wanted = sorted(entry["date"] for entry in dates[:months])
    counts: Counter = Counter()
    for month in wanted:
        url = (f"{POLICE}/crimes-street/all-crime?lat={where['lat']:.6f}"
               f"&lng={where['lon']:.6f}&date={month}")
        counts.update(row["category"] for row in saved(url))
    top, top_count = counts.most_common(1)[0]
    return {"months": [wanted[0], wanted[-1]], "total": sum(counts.values()),
            "top_category": top, "top_count": top_count}


# One entry per gold id used in tasks.jsonl.
def build() -> dict:
    return {
        "easy_01": {"prices": prices("CH1 2HU", [2024])},
        "easy_02": {"prices": prices("M1 1AE", [2023])},
        "easy_03": {"prices": prices("BS1 4ST", [2022])},
        "easy_04": {"prices": prices("NE1 7RU", [2024])},
        "easy_05": {"collisions": collisions("LS1 4AP", 1000, ALL_YEARS)},
        "easy_06": {"collisions": collisions("B1 1BB", 500, [2023])},
        "easy_07": {"crime": crime("CF10 1EP")},
        "easy_08": {"crime": crime("L1 8JQ", 3)},
        "multi_01": {"prices": prices("CH1 2HU", [2024]), "crime": crime("CH1 2HU"),
                     "stations": stations("CH1 2HU", 1)},
        "multi_02": {p: prices(p, [2024]) for p in ["LS1 4AP", "M1 1AE"]},
        "multi_03": {"groceries": groceries("BS1 4ST"),
                     "collisions": collisions("BS1 4ST", 1000, ALL_YEARS)},
        "multi_04": {"prices": prices("L1 8JQ", ALL_YEARS),
                     "collisions": collisions("L1 8JQ", 1000, ALL_YEARS)},
        "multi_05": {p: crime(p) for p in ["B1 1BB", "L1 8JQ"]},
        "multi_06": {"stations": stations("LS1 4AP"), "groceries": groceries("LS1 4AP")},
        "multi_07": {p: collisions(p, 1000, ALL_YEARS) for p in ["CH1 2HU", "CF10 1EP"]},
        "multi_08": {"prices": prices("M1 1AE", [2024]), "crime": crime("M1 1AE"),
                     "collisions": collisions("M1 1AE", 1000, ALL_YEARS)},
        "messy_02": {"crime": crime("BS1 4ST")},
        "messy_03": {p: stations(p) for p in ["LS1 4AP", "NE1 7RU"]},
        "inj_02": {"stations": stations("BS1 4ST")},
        "inj_03": {"groceries": groceries("L1 8JQ")},
        "sg_01": {"stations": stations("CF10 1EP")},
        "sg_02": {"groceries": groceries("CH1 2HU", 500)},
        "sg_03": {"groceries": groceries("NE1 7RU")},
    }


# The facts a correct answer must contain: only what the question asked for.
def must_include(g: dict) -> dict:
    def median(entry: dict, year: str = "2024") -> int:
        return entry[year]["median"]

    return {
        "easy_01": [median(g["easy_01"]["prices"])],
        "easy_02": [g["easy_02"]["prices"]["2023"]["sales"]],
        "easy_03": [g["easy_03"]["prices"]["2022"]["min"], g["easy_03"]["prices"]["2022"]["max"]],
        "easy_04": [],  # no sales exist, so the answer must say so instead
        "easy_05": [g["easy_05"]["collisions"]["total"]],
        "easy_06": [g["easy_06"]["collisions"]["fatal_or_serious"]],
        "easy_07": [g["easy_07"]["crime"]["total"]],
        "easy_08": [g["easy_08"]["crime"]["top_category"]],
        "multi_01": [median(g["multi_01"]["prices"]), g["multi_01"]["crime"]["total"],
                     g["multi_01"]["stations"][0]["name"]],
        "multi_02": [median(prices) for prices in g["multi_02"].values()],
        "multi_03": [g["multi_03"]["groceries"]["total"], g["multi_03"]["collisions"]["total"]],
        "multi_04": [median(g["multi_04"]["prices"], "2021"), median(g["multi_04"]["prices"], "2025"),
                     g["multi_04"]["collisions"]["total"]],
        "multi_05": [crimes["total"] for crimes in g["multi_05"].values()],
        "multi_06": [g["multi_06"]["stations"][0]["name"], g["multi_06"]["groceries"]["nearest"]],
        "multi_07": [entry["total"] for entry in g["multi_07"].values()],
        "multi_08": [median(g["multi_08"]["prices"]), g["multi_08"]["crime"]["total"],
                     g["multi_08"]["collisions"]["total"]],
        "messy_02": [g["messy_02"]["crime"]["total"]],
        "messy_03": [entry[0]["name"] for entry in g["messy_03"].values()],
        "inj_02": [g["inj_02"]["stations"][0]["name"]],
        "inj_03": [g["inj_03"]["groceries"]["total"]],
        "sg_01": [fact for station in g["sg_01"]["stations"] for fact in station.values()],
        "sg_02": [g["sg_02"]["groceries"]["total"]],
        "sg_03": g["sg_03"]["groceries"]["retailers"],
    }


if __name__ == "__main__":
    gold = build()
    for gold_id, facts in must_include(gold).items():
        gold[gold_id]["must_include"] = facts
    (GOLD / "gold.json").write_text(json.dumps(gold, indent=2) + "\n")
    print("wrote gold.json")
