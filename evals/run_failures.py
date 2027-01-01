"""Breaks one service at a time on purpose, while a real browser uses the real website, and marks what a visitor gets.

Everything else is real, as in run_twenty.py. A short failure must not be felt at all. In a long one the website must say
what is missing, keep what still works, invent nothing, and work again when the service is back.

Run: uv run --env-file .env python evals/run_failures.py --run 1
Every case is saved right away. Run it again to continue where it stopped; if nothing is left to play, it only marks again.
Add --only f04 to play one case.
"""

import argparse
import contextlib
import json
import logging
import os
import re
import select
import socket
import socketserver
import sys
import threading
import time
from collections import Counter
from collections.abc import Iterator
from datetime import date
from urllib.parse import urlsplit

import httpx
import httpx2
import redis
from playwright.sync_api import sync_playwright
from run_eval import EVALS, code_version
from run_twenty import count_calls, mark, online, play, start_site

from areabrief import http
from areabrief.lettings import AGENTS

# Give it a new name whenever something in the app changes that a failure can feel.
# failures_v1 is the website as it was before this test was used.
# failures_v2 replaces all dead lines to the database at once and leaves a dead database alone for a moment, shows no homes of
# other towns when it does not know where the town is, and names the websites it could not read.
SYSTEM = "failures_v2"
CASES = json.loads((EVALS / "failures.json").read_text())["cases"]
# The websites behind each service. "internet" is all of them, and "database" and "cache" are programs of our own.
HOSTS = {"ai": ["api.openai.com"], "postcodes": ["api.postcodes.io"], "police": ["data.police.uk"], "search": ["api.tavily.com"],
         "places": ["photon.komoot.io"], "agents": [agent.site for agent in AGENTS], "one agent": ["hunters.com"]}
SETTINGS = {"database": "DATABASE_URL", "cache": "REDIS_URL"}
# How a website can say that something did not work. Words that are always on the page do not count.
ADMITS = re.compile(r"(could not|couldn.t) (be|get|read|look|find|measure|reach|retrieve|check|prove|load|answer|confirm|show|obtain|access)|(cannot|can.t) be reached|"
                    r"not available|unavailable|(did not|didn.t) (answer|work|reply|respond|give|come)|just now|try again|limit is reached|are used up|failed|"
                    r"\bno (data|figures?|answer)\b|\b(have no|not have)\b", re.IGNORECASE)


# ---- Breaking things ----

# Which service is broken now, and how. Without a service, everything works.
class Broken:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.stop()

    def start(self, case: dict) -> None:
        self.service, self.how, self.skip, self.times, self.seen, self.failed = *(case.get(key, 0) for key in ("service", "how", "skip", "times")), 0, 0

    def stop(self) -> None:
        self.start({"service": ""})

    # Must a request to this website fail? The first "skip" get through, and then "times" fail. 0 means all of them.
    def hits(self, host: str) -> bool:
        ours = self.service == "internet" and host not in ("127.0.0.1", "localhost")
        if not ours and not any(f".{host}".endswith("." + one) for one in HOSTS.get(self.service, [])):
            return False
        with self.lock:
            self.seen += 1
            fails = self.seen > self.skip and (not self.times or self.failed < self.times)
            self.failed += fails
            return fails

    # What a broken service gives back. "library" is the web client that asked.
    def answer(self, library, request):
        if self.how == "refused":
            raise library.ConnectError("broken on purpose", request=request)
        if self.how == "garbled":
            return library.Response(200, html="<html><body>Back in a few minutes</body></html>", request=request)
        if self.how == "cut":
            # An answer that stops half way.
            class Half(library.SyncByteStream):
                def __iter__(self):
                    yield b'{"id": "resp_'
                    raise library.RemoteProtocolError("broken on purpose", request=request)
            return library.Response(200, headers={"content-type": "application/json"}, stream=Half(), request=request)
        return library.Response(int(self.how), json={"error": {"message": "broken on purpose"}}, request=request)


# Every web request of this program first goes past "broken". The library of the AI brings a web client of its own, so there are two.
def break_web(broken: Broken) -> None:
    for library in (httpx, httpx2):
        def handle(self, request, send=library.HTTPTransport.handle_request, library=library):
            return broken.answer(library, request) if broken.hits(request.url.host) else send(self, request)

        library.HTTPTransport.handle_request = handle


class Server(socketserver.ThreadingTCPServer):
    allow_reuse_address = daemon_threads = True


# A line to our database, or to our store of saved copies, that can be cut. The app is told to use it instead of the real address.
class Line:
    def __init__(self, setting: str) -> None:
        there = urlsplit(os.environ[setting])
        self.to, self.port, self.ends = (there.hostname, there.port), 0, set()
        self.mend()
        os.environ[setting] = os.environ[setting].replace(f"{there.hostname}:{there.port}", f"127.0.0.1:{self.port}")

    # Take calls, always at the same door.
    def mend(self) -> None:
        line = self

        class Call(socketserver.BaseRequestHandler):
            def handle(self) -> None:
                with socket.create_connection(line.to) as there, contextlib.suppress(OSError):
                    other = {self.request: there, there: self.request}
                    line.ends |= set(other)
                    while True:
                        for end in select.select(list(other), [], [])[0]:
                            if not (data := end.recv(65536)):
                                return
                            other[end].sendall(data)

        self.server = Server(("127.0.0.1", self.port), Call)
        self.port = self.server.server_address[1]
        threading.Thread(target=self.server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True).start()

    # End all open talks. New ones are still possible, as after a restart.
    def cut(self) -> None:
        for end in self.ends:
            with contextlib.suppress(OSError):
                end.shutdown(socket.SHUT_RDWR)
        self.ends = set()

    # Nobody answers any more.
    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()
        self.cut()


# What the visitor does in a case, one step after the other. In between, the service breaks and is repaired again.
def steps(case: dict, broken: Broken, lines: dict[str, Line]) -> Iterator[dict]:
    if "before" in case:
        yield case["before"]
    line = lines.get(case["service"])
    if line:
        line.cut() if case["how"] == "cut" else line.close()
    else:
        broken.start(case)
    yield case["broken"]
    broken.stop()
    if line and case["how"] != "cut":
        line.mend()
    if "after" in case:
        # The visitor comes back a little later. By then the app gives a service that was silent a new chance.
        time.sleep(max([0.0, *(until - time.monotonic() for until in http.silent_until.values())]))
        yield case["after"]


# ---- The marks ----

# For each step of a case, and for each thing we look at, what is wrong with it.
def marks_of(case: dict, turns: list[dict]) -> list[dict[str, list[str]]]:
    found, before, form = [], [], []
    for turn, done in zip([case[part] for part in ("before", "broken", "after") if part in case], turns, strict=False):
        form, text = turn.get("form", form), done["text"]
        marks = mark({key: value for key, value in turn.items() if key != "never"}, done, form, before)
        if not form:
            marks.pop("form", None)
        if "never" in turn:
            # The needs on the card hold the user's own numbers.
            for rule in done["slots"].get("rules", []):
                text = text.replace(rule["text"], " ")
            marks["invents"] = [f"it says {one[0]}" for one in re.finditer(turn["never"], text, re.IGNORECASE)]
        if turn.get("admits"):
            # An error with a reason is fine now, and a figure may be missing. A crash and a wrong figure are not.
            marks["page"] = [one for one in done["problems"] if not re.search(r"answered (429|502|503)$", one)]
            marks["admits"] = [] if ADMITS.search(done["text"]) else ["it does not say that something is missing"]
            if "homes" in marks:
                marks["homes"] = [one for one in marks["homes"] if "None on the screen" not in one and "not sure on the screen" not in one]
        if turn.get("kept"):
            marks["kept"] = [] if done["left"] == turn["say"] else ["the message is gone from the box"]
        before = done["homes"] or before
        found.append(marks)
    return found


# Mark all saved answers, and add them up.
def summarise(records: dict[str, dict]) -> dict:
    well, kinds, short, services = {}, {}, {}, {}
    for case in [one for one in CASES if one["id"] in records]:
        turns = records[case["id"]]["turns"]
        for done, marks in zip(turns, marks_of(case, turns), strict=True):
            done["marks"] = marks
            for kind, wrong in marks.items():
                kinds.setdefault(kind, Counter())["wrong" if wrong else "right"] += 1
        right = well[case["id"]] = not any(wrong for done in turns for wrong in done["marks"].values())
        short.setdefault("short failures that nobody felt" if case["times"] else "long failures with an honest answer", []).append(right)
        services.setdefault(case["service"], []).append(right)
    waits = [records[case["id"]]["turns"]["before" in case]["seconds"] for case in CASES if case["id"] in well]
    count = lambda found: f"{sum(found)} of {len(found)}"
    return {"failure_recovery": count(well.values()), **{kind: count(found) for kind, found in short.items()},
            "by_service": {name: count(found) for name, found in services.items()},
            "marks": {kind: f"{found['right']} of {found.total()}" for kind, found in sorted(kinds.items())},
            # How long a visitor waits for an answer while the service is broken.
            "seconds_while_broken": {"middle": sorted(waits)[len(waits) // 2], "slowest": max(waits)},
            "cost_usd": round(sum(record["cost_usd"] for record in records.values()), 4)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=int, default=1, help="use 2, 3... to repeat a full run")
    parser.add_argument("--only", choices=[case["id"] for case in CASES], help="play just this case")
    args = parser.parse_args()

    path = EVALS / "results" / f"{SYSTEM}_run{args.run}.json"
    saved = json.loads(path.read_text()) if path.exists() else {
        "meta": {"system": SYSTEM, "commit": code_version(), "date": date.today().isoformat()}, "summary": None, "records": {}}
    records = saved["records"]
    logging.disable(logging.ERROR)  # every failure would fill the screen
    left = [(number, case) for number, case in enumerate(CASES, 1) if case["id"] not in records and args.only in (None, case["id"])]
    if left:
        site, calls, broken = start_site(fresh=True), [], Broken()
        store = redis.Redis.from_url(os.environ["REDIS_URL"])
        lines = {name: Line(setting) for name, setting in SETTINGS.items()}
        break_web(broken)
        count_calls(calls)
        with sync_playwright() as play_with:
            browser = play_with.chromium.launch(channel="chrome", args=["--enable-unsafe-swiftshader"])
            for number, case in left:
                print(f"{case['id']}: {case['why']}", flush=True)
                calls.clear()
                store.flushdb()  # a saved copy would hide the failure
                done = play(browser, site, 100 + number, {"turns": steps(case, broken, lines)}, [])
                # Without internet, everything would look like a failure of ours.
                if not online():
                    sys.exit(f"There is no internet, so {case['id']} is not saved. Run this again when it is back.")
                records[case["id"]] = done | {"cost_usd": round(sum(call["cost_usd"] for call in calls), 6)}
                path.write_text(json.dumps(saved, indent=1, ensure_ascii=False) + "\n")
            browser.close()
    saved["summary"] = summarise(records)
    path.write_text(json.dumps(saved, indent=1, ensure_ascii=False) + "\n")
    for case in [one for one in CASES if one["id"] in records]:
        wrong = [f"step {number}, {kind}: {one}" for number, done in enumerate(records[case["id"]]["turns"], 1) for kind, found in done["marks"].items() for one in found]
        print(case["id"], "right" if not wrong else "WRONG", case["why"][:90], *(f"\n       {one[:300]}" for one in wrong))
    print(json.dumps(saved["summary"], indent=2))


if __name__ == "__main__":
    main()
