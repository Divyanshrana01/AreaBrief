# Tests for the program that breaks services on purpose. No browser, AI, database or internet, only small servers on this computer.
import socket
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import httpx
import httpx2
import openai
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "evals"))

import run_failures
import run_twenty
from run_failures import ADMITS, CASES, HOSTS, Broken, Line, break_web, marks_of, steps

from areabrief import http


# Both web clients are put back after each test.
@pytest.fixture
def broken(monkeypatch):
    for library in (httpx, httpx2):
        monkeypatch.setattr(library.HTTPTransport, "handle_request", library.HTTPTransport.handle_request)
    found = Broken()
    break_web(found)
    return found


# A website on this computer that always says the same.
@pytest.fixture
def website():
    class Hello(BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b'{"all": "well"}')

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Hello)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}/"
    server.shutdown()


def test_the_cases_can_be_played():
    assert len({case["id"] for case in CASES}) == len(CASES) >= 20
    for case in CASES:
        assert case["service"] in {*HOSTS, "internet", "database", "cache"} and case["how"] in {"refused", "cut", "garbled", "429", "432", "500", "503"}, case["id"]
        # Only a long failure needs a repair, and only then the website has to say that something is missing.
        assert ("after" in case) == (case["times"] == 0) == bool(case["broken"].get("admits")), case["id"]


# Which requests fail: only those to the broken service, after the first few, and so many as the case says.
def test_which_requests_fail():
    broken = Broken()
    assert not broken.hits("data.police.uk")
    broken.start({"service": "police", "how": "503", "skip": 1, "times": 2})
    assert [broken.hits(host) for host in ("data.police.uk", "api.postcodes.io", "data.police.uk", "data.police.uk", "data.police.uk")] == [False, False, True, True, False]
    broken.start({"service": "internet", "how": "refused", "skip": 0, "times": 0})
    assert broken.hits("any.example") and broken.hits("data.police.uk") and not broken.hits("127.0.0.1")
    broken.stop()
    assert not broken.hits("any.example")
    # A website with or without "www." is the same one.
    broken.start({"service": "one agent", "how": "refused", "skip": 0, "times": 0})
    assert broken.hits("www.hunters.com") and not broken.hits("nothunters.com")


# The app has two web clients, because the library of the AI brings its own. Both must break, and both must work again.
@pytest.mark.parametrize("library", [httpx, httpx2])
def test_both_web_clients_break(broken, website, monkeypatch, library):
    monkeypatch.setitem(HOSTS, "police", ["127.0.0.1"])
    case = {"service": "police", "skip": 0, "times": 0}
    with library.Client() as client:
        assert client.get(website).json() == {"all": "well"}
        broken.start(case | {"how": "refused"})
        with pytest.raises(library.ConnectError):
            client.get(website)
        broken.start(case | {"how": "cut"})
        with pytest.raises(library.RemoteProtocolError):
            client.get(website)
        broken.start(case | {"how": "429"})
        assert client.get(website).status_code == 429
        broken.start(case | {"how": "garbled"})
        assert client.get(website).text.startswith("<html>") and client.get(website).status_code == 200
        broken.stop()
        assert client.get(website).json() == {"all": "well"}


# The library of the AI must see real errors, and one lost answer must be tried again.
def test_the_library_of_the_ai_sees_it(broken):
    ai = openai.OpenAI(api_key="none", max_retries=0)
    for how, error in (("refused", openai.APIConnectionError), ("cut", openai.APIConnectionError), ("429", openai.RateLimitError), ("500", openai.InternalServerError)):
        broken.start({"service": "ai", "how": how, "skip": 0, "times": 0})
        with pytest.raises(error):
            ai.models.list()


# A line to a small program that sends back what it hears.
@pytest.fixture
def line(monkeypatch):
    def echo(server):
        while True:
            one, _ = server.accept()
            threading.Thread(target=lambda one=one: [one.sendall(data) for data in iter(lambda: one.recv(100), b"")], daemon=True).start()

    server = socket.create_server(("127.0.0.1", 0))
    threading.Thread(target=echo, args=(server,), daemon=True).start()
    monkeypatch.setenv("SOME_URL", f"postgresql://me:secret@127.0.0.1:{server.getsockname()[1]}/records")
    found = Line("SOME_URL")
    yield found
    found.close()


def call(line) -> socket.socket:
    return socket.create_connection(("127.0.0.1", line.port), timeout=2)


def talk(one) -> bytes:
    one.sendall(b"hello")
    return one.recv(100)


# What is sent comes back, a cut ends open talks, and a closed line takes no new ones.
def test_the_line_can_be_cut(line):
    assert run_failures.os.environ["SOME_URL"] == f"postgresql://me:secret@127.0.0.1:{line.port}/records"
    first = call(line)
    assert talk(first) == b"hello" == talk(first)
    line.cut()
    assert first.recv(100) == b"" and talk(call(line)) == b"hello"
    second = call(line)
    assert talk(second) == b"hello"
    line.close()
    assert second.recv(100) == b""
    with pytest.raises(ConnectionRefusedError):
        call(line)
    line.mend()
    assert talk(call(line)) == b"hello"


# The service breaks after the first step and is repaired before the last one. By then the app has to give it a new chance.
def test_the_steps_of_a_case(monkeypatch):
    waited = []
    monkeypatch.setattr(run_failures.time, "sleep", waited.append)
    monkeypatch.setattr(run_failures.time, "monotonic", lambda: 100.0)
    monkeypatch.setattr(http, "silent_until", {"data.police.uk": 127.0, "old.example": 20.0})
    case = {"service": "police", "how": "refused", "skip": 0, "times": 0, "before": {"say": "one"}, "broken": {"say": "two"}, "after": {"say": "three"}}
    broken, seen = Broken(), []
    for turn in steps(case, broken, {}):
        seen.append((turn["say"], broken.hits("data.police.uk"), list(waited)))
    assert seen == [("one", False, []), ("two", True, []), ("three", False, [27.0])]


# The same for the lines. After a cut new calls are possible at once, and after the repair they always are.
@pytest.mark.parametrize("how", ["cut", "refused"])
def test_a_line_breaks_too(line, how):
    first = call(line)
    assert talk(first) == b"hello"
    case = {"service": "database", "how": how, "times": 0, "broken": {"step": "broken"}, "after": {"step": "after"}}
    for turn in steps(case, Broken(), {"database": line}):
        if turn["step"] == "after" or how == "cut":
            assert talk(call(line)) == b"hello"
        else:
            with pytest.raises(ConnectionRefusedError):
                call(line)
        assert first.recv(100) == b""


STEP = {"goes": ["ask"], "said": "", "problems": [], "text": "", "slots": {}, "homes": [], "places": [], "left": ""}


# In a long failure the website must admit it and invent nothing. Then an error with a reason is fine, but a crash never is.
def test_marks_of_a_long_failure():
    def wrong(turn=(), **done):
        case = {"service": "police", "times": 0, "broken": {"goes": "ask", "admits": True, "never": r"[\d,]+ crimes"} | dict(turn)}
        return {kind: found for kind, found in marks_of(case, [STEP | done])[0].items() if found}

    honest = "The police service did not answer, so I have no figure. Try again."
    assert wrong(text=honest, problems=["/brief answered 503"]) == {}
    assert wrong(text=honest, problems=["/brief answered 500"]) == {"page": ["/brief answered 500"]}
    assert wrong(text=honest, problems=["x is not defined"]) == {"page": ["x is not defined"]}
    assert wrong(text="There were 0 crimes.") == {"admits": ["it does not say that something is missing"], "invents": ["it says 0 crimes"]}
    # What the user typed is still in the box, so nobody has to type it again.
    first = {"say": "a room", "kept": True}
    assert wrong(first, text=honest, left="a room") == {} and wrong(first, text=honest) == {"kept": ["the message is gone from the box"]}


# The needs on the card hold the user's own numbers, so those are not invented.
def test_their_own_numbers_are_not_invented():
    case = {"times": 0, "broken": {"goes": "search", "admits": True, "never": "£[\\d,]+ a month"}}
    rent = {"about": "rent", "measure": "Rent", "compare": "at most", "limit": 800, "unit": "£ a month", "text": "Rent: at most £800 a month"}
    done = STEP | {"goes": ["search"], "text": "Rent: at most £800 a month\nI could not read the adverts just now.", "slots": {"rules": [rent]}}
    assert not any(marks_of(case, [done])[0].values())
    assert marks_of(case, [done | {"text": done["text"] + " £650 a month"}])[0]["invents"] == ["it says £650 a month"]


# A figure may be missing while its service is gone. A wrong one may not be there, and afterwards none may be missing.
def test_a_missing_figure_is_fine_only_while_it_is_broken(monkeypatch):
    monkeypatch.setattr(run_twenty, "own_figure", lambda measure, postcode: 405)
    rule = {"about": "place", "measure": "Distance to the nearest railway station", "compare": "at most", "limit": 1000, "unit": "metres", "text": ""}
    case = {"times": 0, "broken": {"goes": "check", "admits": True}, "after": {"goes": "check"}}

    def home(value, result):
        facts = [] if value is None else [{"rule": 1, "value": value}]
        return STEP | {"goes": ["check"], "text": "no data", "slots": {"rules": [rule]}, "places": [{"listing": {"postcode": "CH1 3DN"}, "facts": facts, "result": result}]}

    missing, right, wrong = home(None, "not sure"), home(405, "fits"), home(7, "fits")
    assert [bool(one["homes"]) for one in marks_of(case, [missing, right])] == [False, False]
    assert [bool(one["homes"]) for one in marks_of(case, [wrong, missing])] == [True, True]


# Words the website always shows are no confession, and a short failure must not show one.
def test_what_counts_as_admitting():
    for normal in ("Check before you pay. I have not checked their homes, prices or owners, and I cannot put them on the map.", "En suite (I cannot check this)",
                   "31 more homes do not fit what you need. The cheapest of them is £598 a month."):
        assert not ADMITS.search(normal), normal
    for honest in ("The language model cannot be reached just now. Try again in a minute.", "I could not read the student housing sites just now", "We have no data for the station.",
                   "The crime look-up did not work.", "The records database is not available."):
        assert ADMITS.search(honest), honest
    case = {"times": 1, "broken": {"goes": "ask"}}
    assert marks_of(case, [STEP | {"text": "The language model cannot be reached just now."}])[0]["page"]
    assert not any(marks_of(case, [STEP | {"text": "Chester station is 405 m away."}])[0].values())
