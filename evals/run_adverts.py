# Lets the AI copy the homes from saved advert pages, and marks them against answers written beforehand.
# Run: uv run --env-file .env python evals/run_adverts.py --run 1
# The right answers are in advert_answers.csv, and how they are marked is in pass_mark_adverts.md.
# Add --save once to fetch the pages again if data/advert_pages/ is empty. A page that has changed since is refused.
# Every page is saved right away. Run it again to continue where it stopped; if nothing is left, it only marks again.
import argparse
import csv
import datetime
import hashlib
import json
from pathlib import Path

import httpx
import openai
from run_eval import EVALS, LONGEST_WAIT_S, MAX_WAITS, Patient, code_version
from scoring import INPUT_PRICE, OUTPUT_PRICE

from areabrief.adverts import FoundHome, _marks, copy_page, is_on, rent_a_month
from areabrief.graph.agent import add_usage
from areabrief.llm import MODEL, get_llm

# Give the reader a new name whenever its rules or checks change, so two versions never share a results file.
# adverts_v2 also lets code leave out a home when the page says it is gone. What the AI is told did not change.
SYSTEM = "adverts_v2"
PAGES = json.loads((Path(__file__).parent / "advert_pages.json").read_text())
ANSWERS = Path(__file__).parent / "advert_answers.csv"
# The page text belongs to the websites, so it stays on this computer and is not in git.
SAVED = Path(__file__).parents[1] / "data" / "advert_pages"
# Agreed before the first run. See pass_mark_adverts.md.
PASS_MARK = {"rooms_found": 0.90, "rooms_true": 0.95, "details_right": 0.90}


# The right answers for each page. A page without homes has one line with "none", so a forgotten page is noticed.
def read_answers(path: Path, pages: list[str]) -> dict[str, list[dict]]:
    answers: dict[str, list[dict]] = {}
    with path.open(newline="", encoding="utf-8-sig") as file:
        for number, row in enumerate(csv.DictReader(file), 2):
            row = {name: (value or "").strip() for name, value in row.items() if name}
            if not any(row.values()):
                continue
            homes = answers.setdefault(row["page"], [])
            if row["building"].lower() == "none":
                continue
            kinds = [kind.strip().lower() for kind in row["kind"].split("|")]
            try:
                # The same shape as the AI fills in, so a typing mistake is found here and not in the scores.
                for kind in kinds:
                    home = FoundHome(building=row["building"], street="", postcode="", what=row["what"], kind=kind, when="", link="",
                                     rent=row["rent"].replace("£", "").replace(",", ""), per=row["per"].lower(), bedrooms=row["bedrooms"] or None)
            except ValueError:
                raise SystemExit(f"{path.name}, line {number}: please check the kind, rent, per and bedrooms") from None
            homes.append({"building": home.building, "what": home.what, "kind": kinds, "rent": home.rent, "per": home.per, "bedrooms": home.bedrooms})
    for page in pages:
        if page not in answers:
            raise SystemExit(f"{path.name}: page {page} has no answers yet. Write its homes, or one line with none.")
    return answers


def _month(home: dict) -> int:
    return rent_a_month(FoundHome.model_construct(rent=home["rent"], per=home["per"]))


# Two names for one building. One may be longer, but a different house number is a different house.
def _same_building(one: str, other: str) -> bool:
    return bool(_marks(one)) and bool(_marks(other)) and (_marks(one) <= _marks(other) or _marks(other) <= _marks(one))


# Put the copied homes next to the right ones. A home is found if its building and rent are right.
# £1 of difference is allowed, because a page may round its own monthly rent.
def mark(right: list[dict], copied: list[dict]) -> dict:
    left, found, missed, wrong = list(copied), 0, [], []
    for answer in right:
        same = [home for home in left if _same_building(answer["building"], home["building"]) and abs(_month(answer) - _month(home)) <= 1]
        name = f"{answer['building']}, {answer['what']}"
        if not same:
            missed.append(f"{name}: £{answer['rent']:g} a {answer['per']}")
            continue
        # Rooms can share a rent, so take the one with the closest name.
        best = max(same, key=lambda home: len(_marks(answer["what"]) & _marks(home["what"])))
        left.remove(best)
        found += 1
        if best["kind"] not in answer["kind"]:
            wrong.append(f"{name}: kind is {best['kind']}")
        elif answer["bedrooms"] is not None and best["bedrooms"] != answer["bedrooms"]:
            wrong.append(f"{name}: bedrooms is {best['bedrooms']}")
    return {"found": found, "missed": missed, "wrong_details": wrong,
            "invented": [f"{home['building']}, {home['what']}: £{home['rent']:g} a {home['per']}" for home in left]}


# All the scores for one run.
def summarise(records: dict[str, dict], answers: dict[str, list[dict]]) -> dict:
    marks = {page: records[page]["marks"] for page in answers}
    found, invented = (sum(one) for one in zip(*((mark["found"], len(mark["invented"])) for mark in marks.values()), strict=True))
    right, wrong = sum(map(len, answers.values())), sum(len(mark["wrong_details"]) for mark in marks.values())
    usage: dict = {}
    for page in answers:
        usage = add_usage(usage, records[page]["usage"])
    cost = usage.get("input_tokens", 0) * INPUT_PRICE + usage.get("output_tokens", 0) * OUTPUT_PRICE
    return {
        "pages": len(answers), "rooms": right,
        "rooms_found": round(found / right, 3) if right else None,
        "rooms_true": round(found / (found + invented), 3) if found + invented else None,
        "details_right": round(1 - wrong / found, 3) if found else None,
        "rooms_on_pages_without_rents": sum(len(marks[page]["invented"]) for page, homes in answers.items() if not homes),
        "pages_all_right": sum(not (mark["missed"] or mark["invented"] or mark["wrong_details"]) for mark in marks.values()),
        # Homes the AI copied that our code threw away, because the building or rent is not on the page.
        "stopped_by_code": sum(records[page]["stopped"] for page in answers),
        "llm_calls": usage.get("llm_calls", 0), "cost_usd": round(cost, 5),
    }


# The saved text of a page. It must be the same text the right answers were written for.
def page_text(page: dict) -> str:
    path = SAVED / f"{page['page']}.txt"
    if not path.exists():
        raise SystemExit(f"{path} is missing. Run this with --save first.")
    text = path.read_text(encoding="utf-8")
    if hashlib.sha256(text.encode()).hexdigest() != page["sha256"]:
        raise SystemExit(f"{path} is not the text the answers were written for.")
    return text


def save_pages() -> None:
    from areabrief.adverts import tidy_page
    from areabrief.homes import search, site_of

    SAVED.mkdir(parents=True, exist_ok=True)
    for page in PAGES:
        path = SAVED / f"{page['page']}.txt"
        if path.exists():
            continue
        found = search({"query": f"student accommodation in {page['town']}", "include_domains": [site_of(page["url"])], "include_raw_content": True})
        text = next((tidy_page(one.get("raw_content") or "") for one in found if one["url"].split("?")[0].rstrip("/") == page["url"]), "")
        if hashlib.sha256(text.encode()).hexdigest() == page["sha256"]:
            path.write_text(text, encoding="utf-8")
        else:
            print(f"page {page['page']} has changed or was not found, so it was not saved: {page['url']}")


# Read one page as the app does: the AI copies, code throws away what is not on the page, and a room counts once.
def read(llm, page: dict) -> dict:
    text = page_text(page)
    copied, usage = copy_page(llm, page["url"], text)
    kept = {(frozenset(_marks(home.building)), home.what[:60].lower(), rent_a_month(home)): home for home in reversed(copied) if is_on(home, text)}
    return {"homes": [home.model_dump() for home in reversed(kept.values())], "stopped": sum(not is_on(home, text) for home in copied), "usage": usage}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=int, default=1, help="use 2, 3... to repeat a full run")
    parser.add_argument("--save", action="store_true", help="fetch the pages that are not saved yet, and stop")
    parser.add_argument("--check", action="store_true", help="only check that the answers are complete, with no AI")
    args = parser.parse_args()
    if args.save:
        return save_pages()

    answers = read_answers(ANSWERS, [page["page"] for page in PAGES])
    # The answers may hold a worked example that is not a test page.
    answers = {page["page"]: answers[page["page"]] for page in PAGES}
    if args.check:
        for page in PAGES:
            print(f"page {page['page']}: {len(answers[page['page']])} homes")
        return None

    name = f"{SYSTEM}_{MODEL}_run"
    path = EVALS / "results" / f"{name}{args.run}.json"
    saved = json.loads(path.read_text()) if path.exists() else {"meta": {
        "system": SYSTEM, "model": MODEL, "provider": "openai", "temperature": "default", "commit": code_version(),
        "date": datetime.datetime.now(datetime.UTC).date().isoformat(), "price": "$0.10 in, $0.50 out per 1M tokens",
        # The answers used, so a later change to them can be noticed.
        "answers_sha256": hashlib.sha256(ANSWERS.read_bytes()).hexdigest(),
    }, "summary": None, "records": {}}
    if saved["meta"]["answers_sha256"] != hashlib.sha256(ANSWERS.read_bytes()).hexdigest():
        raise SystemExit("The right answers changed after this run. They must stay as they were.")
    records = saved["records"]

    llm = get_llm(max_retries=0, http_client=httpx.Client(transport=Patient()), longest=LONGEST_WAIT_S * MAX_WAITS)
    for page in PAGES:
        if page["page"] in records:
            continue
        try:
            records[page["page"]] = read(llm, page)
        except (openai.APITimeoutError, ValueError) as error:
            raise SystemExit(f"page {page['page']} was not read ({type(error).__name__}), nothing was lost, run again to continue") from None
        path.write_text(json.dumps(saved, indent=1, ensure_ascii=False) + "\n")
        print("page", page["page"], "read")

    for number, homes in answers.items():
        records[number]["marks"] = mark(homes, records[number]["homes"])
    saved["summary"] = summarise(records, answers)
    # The same scores without the pages the reader was tried on while it was built.
    saved["summary"]["not_seen_before"] = summarise(records, {page["page"]: answers[page["page"]] for page in PAGES if not page["seen_before"]})
    path.write_text(json.dumps(saved, indent=1, ensure_ascii=False) + "\n")
    print(json.dumps(saved["summary"], indent=2))

    # The pass mark is for the average of three full runs.
    runs = [json.loads(one.read_text())["summary"] for one in sorted(path.parent.glob(f"{name}*.json"))]
    runs = [run for run in runs if run]
    print(f"\nAverage of {len(runs)} full runs (the pass mark needs 3):")
    for score, needed in PASS_MARK.items():
        print(f"  {score}: {sum(run[score] or 0 for run in runs) / len(runs):.3f}, needs {needed:.2f}")
    print(f"  rooms_on_pages_without_rents: {sum(run['rooms_on_pages_without_rents'] for run in runs)}, needs 0")
    return None


if __name__ == "__main__":
    main()
