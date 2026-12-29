# Calls the live APIs once and saves every reply, so eval runs can replay them.
# Run: uv run --env-file .env python scripts/record_fixtures.py
# Files already saved are kept, so the data stays frozen. Delete a file to record it again.
import gzip
import json
import time
from pathlib import Path

import httpx

from areabrief.http import fixture_path, get_json
from areabrief.tools.crime import API, MAX_MONTHS

EVALS = Path(__file__).parent.parent / "evals"
FIXTURES = EVALS / "fixtures"
POSTCODES_API = "https://api.postcodes.io/postcodes"


# Fetch one URL (unless already saved) and return the saved reply.
def record(url: str) -> dict:
    path = fixture_path(url, str(FIXTURES))
    if not path.exists():
        try:
            saved = {"status": 200, "body": get_json(url)}
        # An error like 404 is a real answer too, so save it.
        except httpx.HTTPStatusError as error:
            saved = {"status": error.response.status_code, "body": None}
        path.write_bytes(gzip.compress(json.dumps(saved).encode(), mtime=0))
        # Stay well under the police API's rate limit.
        time.sleep(0.2)
    return json.loads(gzip.decompress(path.read_bytes()))


def main() -> None:
    FIXTURES.mkdir(exist_ok=True)
    tasks = [json.loads(line) for name in ("tasks.jsonl", "tasks_v2.jsonl")
             for line in (EVALS / name).read_text().splitlines() if line]
    codes = {code for task in tasks for code in task["postcodes"]}
    # The homes in the test of the team.
    codes |= {home["postcode"] for task in json.loads((EVALS / "team_tasks.json").read_text()) for home in task["listings"]}
    postcodes = sorted({code.replace(" ", "").upper() for code in codes})

    dates = record(f"{API}/crimes-street-dates")["body"]
    months = [entry["date"] for entry in dates[:MAX_MONTHS]]

    for code in postcodes:
        reply = record(f"{POSTCODES_API}/{code}")
        if reply["status"] != 200:
            print(code, "status", reply["status"])
            continue
        # Same rounding as get_crime, so the addresses match exactly.
        lat, lon = reply["body"]["result"]["latitude"], reply["body"]["result"]["longitude"]
        for month in months:
            record(f"{API}/crimes-street/all-crime?lat={lat:.6f}&lng={lon:.6f}&date={month}")
        print(code, "saved")


if __name__ == "__main__":
    main()
