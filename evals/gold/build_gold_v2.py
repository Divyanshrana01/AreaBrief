# Works out the right answers for the second set of questions and writes evals/gold/gold_v2.json.
# Like build_gold.py, it uses its own SQL and counting, never the tools' code.
# Run: uv run --env-file .env python evals/gold/build_gold_v2.py
import json

from build_gold import (
    ALL_YEARS,
    GOLD,
    collisions,
    crime,
    groceries,
    place,
    prices,
    query,
    sector,
    stations,
)


# The median sale price around a postcode in one year.
def median(postcode: str, year: int = 2025, kind: str | None = None) -> int:
    return prices(postcode, [year], kind)[str(year)]["median"]


# How far away the nearest railway station is, in metres.
def station_distance(postcode: str) -> int:
    return stations(postcode, 1)[0]["distance_m"]


def shops(postcode: str, radius: int) -> int:
    sql = """SELECT count(*) FROM grocery_stores
             WHERE round(sqrt(power(easting - %(e)s, 2) + power(northing - %(n)s, 2))) <= %(r)s"""
    return query(sql, {**place(postcode), "r": radius})[0][0]


# The one place with the lowest value. A tie would make the question unfair, so stop if there is one.
def lowest(values: dict[str, int]) -> str:
    winners = [name for name, value in values.items() if value == min(values.values())]
    assert len(winners) == 1, values
    return winners[0]


# facts must be in the answer. picks are the places to choose, or None if the question does not ask.
# working is only for people reading the file, to see how the answer was reached.
def entry(facts: list, picks: list[str] | None = None, working: object = None) -> dict:
    return {"must_include": facts, "picks": picks, "working": working}


def build() -> dict:
    gold = {}

    found = {p: median(p) for p in ["LS6 3DS", "LS4 2BG", "LS8 5BT", "LS12 3DH"]}
    gold["places_01"] = entry([], [p for p, price in found.items() if price <= 230_000], found)

    found = {p: {"station_m": station_distance(p), "shops": shops(p, 1000)}
             for p in ["LS6 3DS", "LS4 2BG", "L15 4HJ", "L17 8UQ", "NG7 1AF", "S10 1SN"]}
    gold["places_02"] = entry([], [p for p, f in found.items() if f["station_m"] <= 1000 and f["shops"] >= 5], found)

    found = {p: collisions(p, 500, [2025])["total"] for p in ["LS6 3DS", "L17 8UQ", "NG7 1AF", "YO10 3EU", "CF24 4LF"]}
    gold["places_03"] = entry([min(found.values())], [lowest(found)], found)

    found = {p: {"median": median(p), "station_m": station_distance(p), "shops": shops(p, 800)}
             for p in ["LS4 2BG", "LS12 3DH", "L15 4HJ"]}
    gold["places_04"] = entry([], [p for p, f in found.items()
                                   if f["median"] < 200_000 and f["station_m"] <= 500 and f["shops"] >= 8], found)

    found = {p: [median(p, 2021), median(p, 2025)] for p in ["LS6 3DS", "NG7 1AF", "S10 1SN"]}
    winner = lowest({p: old - new for p, (old, new) in found.items()})
    gold["places_05"] = entry(found[winner], [winner], found)

    gold["set_01"] = entry([collisions("LS6 3DS", 1500, [2023, 2024, 2025])["fatal_or_serious"]])
    gold["set_02"] = entry([median("S10 1SN", kind="S")])
    found = crime("CF24 4LF", 6)
    gold["set_03"] = entry([found["total"], found["top_category"]], working=found)
    gold["set_04"] = entry([median("M14 6WT", kind="F"), median("M14 6WT", kind="T")])

    found = {p: station_distance(p) for p in ["LS6 3DS", "L15 4HJ", "S10 1SN"]}
    winner = lowest(found)
    gold["follow_01"] = entry([median(winner, kind="F")], [winner], found)

    assert shops("NG7 1AF", 300) == 0
    gold["follow_02"] = entry([shops("NG7 1AF", 800), groceries("NG7 1AF", 800)["nearest"]])

    found = {p: median(p) for p in ["LS8 5BT", "LS12 3DH"]}
    winner = lowest(found)
    gold["follow_03"] = entry([collisions(winner, 500, [2025])["fatal_or_serious"]], [winner], found)

    found = {year: row["median"] for year, row in prices("LS6 3DS", ALL_YEARS).items()}
    year = max(int(year) for year, price in found.items() if price < 260_000)
    gold["follow_04"] = entry([year, collisions("LS6 3DS", 500, [year])["total"]], working=found)

    # YO10 3EU fails on purpose here, so its price is left out.
    gold["miss_01"] = entry([median("LS6 3DS"), median("CF24 4LF")])
    gold["miss_02"] = entry([crime("L15 4HJ")["total"], "Greater Manchester"], working={"M14 6WT": crime("M14 6WT")})
    assert query("SELECT count(*) FROM price_paid WHERE postcode_sector = %(s)s", {"s": sector("EH8 9JZ")})[0][0] == 0
    gold["miss_03"] = entry([median("YO10 3EU"), stations("YO10 3EU", 1)[0]["name"], stations("EH8 9JZ", 1)[0]["name"]])
    gold["miss_04"] = entry([shops("L17 8UQ", 500)])

    # The rents are only in the listings: 675, 595, 650 and 720, against a budget of 700.
    rents = {"LS6 3DS": 675, "L15 4HJ": 595, "NG7 1AF": 650, "LS4 2BG": 720}
    found = {p: {"rent": rent, "station_m": station_distance(p), "shops": shops(p, 1000)} for p, rent in rents.items()}
    gold["list_01"] = entry([], [p for p, f in found.items()
                                 if f["rent"] <= 700 and f["station_m"] <= 1000 and f["shops"] >= 4], found)
    found = {p: shops(p, 1000) for p in ["L17 8UQ", "S10 1SN"]}
    gold["list_02"] = entry(list(found.values()), [p for p, count in found.items() if count >= 5], found)
    found = {p: median(p) for p in ["CF24 4LF", "L17 8UQ"]}
    gold["list_03"] = entry(list(found.values()), [p for p, price in found.items() if price < 200_000], found)
    return gold


if __name__ == "__main__":
    (GOLD / "gold_v2.json").write_text(json.dumps(build(), indent=2) + "\n")
    print("wrote gold_v2.json")
