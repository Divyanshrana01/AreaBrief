# Opens our real pages in a real browser and uses them like a visitor. The other page tests only read the files, so they
# stay green when a map is gone. Our server is the real one. Only the AI, the web and the records are pretend here, so
# this costs nothing and gives the same answers every time.
# It needs Google Chrome, and the internet for the map library. Without them these tests are skipped, but never on GitHub.
# To use another browser: TEST_BROWSER=firefox uv run pytest tests/test_pages.py
import json
import os
import threading
import time
from types import SimpleNamespace

import httpx
import openai
import pytest
import uvicorn
from playwright.sync_api import Error, expect, sync_playwright
from test_plan import FakeLLM, listings, needs

from areabrief import api
from areabrief.adverts import Home, HomesFound, Room
from areabrief.graph.plan import Listing, Rule
from areabrief.graph.team import Fact
from areabrief.homes import Link, PlacesToLook
from areabrief.schemas import Briefing, Finding
from areabrief.tools import TEAM_TOOLS
from areabrief.tools.postcode import PostcodeResult

BROWSER = os.environ.get("TEST_BROWSER", "chrome")
MAP_LIBRARY = "https://unpkg.com/maplibre-gl@5.24.2/dist/maplibre-gl.js"

RENT = Rule(about="rent", measure="Rent", compare="at most", limit=700, unit="£ a month")
STATION = Rule(about="place", measure="Distance to the nearest railway station", compare="at most", limit=1000, unit="metres")
BUS = STATION.model_copy(update={"measure": "Distance to the nearest bus stop", "limit": 400})
CHESTER, NORTH, UNIVERSITY = [-2.8921, 53.1924], [-2.8915, 53.1967], [-2.8993, 53.2003]
SPOTS = [{"kind": "store", "name": "Tesco Chester", "metres": 162, "centre": [-2.8914, 53.1910]},
         {"kind": "station", "name": "Chester Rail Station", "metres": 961, "centre": [-2.8796, 53.1967]},
         {"kind": "bus", "name": "Hoole Way", "metres": 48, "centre": [-2.8917, 53.1927]}]
# What the front page gets for one postcode: the same shape as /around, with one record of each kind.
AROUND = {
    "postcode": "CH1 2HU", "local_authority": "Cheshire West and Chester", "easting": 340494, "northing": 366521, "centre": CHESTER,
    "circle": [CHESTER, NORTH, CHESTER], "box": [[-2.93, 53.17], [-2.85, 53.17], [-2.85, 53.22], [-2.93, 53.22], [-2.93, 53.17]],
    "station": {"name": "Chester Rail Station", "atco_code": "9100CHST", "distance_m": 961}, "stores_1km": 9, "collisions_1km": 147,
    "sector": "CH1 2", "prices": [{"year": 2025, "sales": 43, "median": 310000, "min": 42500, "max": 1000000}],
    "points": {"collisions": [[-2.8944, 53.1953, 3, 350]], "stores": [[-2.8914, 53.1910, "Tesco Chester", 162]],
               "stations": [[-2.8796, 53.1967, "Chester Rail Station", 961]]},
}


# Leave these tests out on a computer that cannot run them. On GitHub they must run, so a missing browser is a failure there.
def cannot_run(reason: str) -> None:
    if os.environ.get("CI"):
        pytest.fail(reason)
    pytest.skip(reason)


# Our real server, on a free port.
@pytest.fixture(scope="module")
def site():
    server = uvicorn.Server(uvicorn.Config(api.app, port=0, log_level="warning"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    while not server.started:
        time.sleep(0.02)
    yield f"http://127.0.0.1:{server.servers[0].sockets[0].getsockname()[1]}"
    server.should_exit = True
    thread.join()


@pytest.fixture(scope="module")
def browser():
    try:
        httpx.head(MAP_LIBRARY, timeout=10).raise_for_status()
    except httpx.HTTPError:
        cannot_run("the map library cannot be reached")
    with sync_playwright() as play:
        try:
            # A computer without a graphics card can still draw the maps, only slower.
            started = (play.chromium.launch(channel="chrome", args=["--enable-unsafe-swiftshader"]) if BROWSER == "chrome"
                       else getattr(play, BROWSER).launch())
        except Error:
            cannot_run(f"{BROWSER} is not installed")
        yield started
        started.close()


# Opens one of our pages. At the end, no page may have an error in its log.
@pytest.fixture
def visit(browser, site):
    pages = []

    def go(address: str, width: int = 1280, calm: bool = True, ignore: str = "", map_library: bool = True):
        context = browser.new_context(viewport={"width": width, "height": 800}, reduced_motion="reduce" if calm else "no-preference")
        page = context.new_page()
        page.set_default_timeout(15_000)
        page.problems = []
        page.on("pageerror", lambda error: page.problems.append(str(error)))
        page.on("console", lambda said: page.problems.append(said.text) if said.type == "error" else None)
        # Our own site and the map library are real. The street map is empty, and there are no fonts from the web.
        page.route(lambda url: not url.startswith((site, "https://unpkg.com/")) and url.startswith("http"), empty_web)
        if not map_library:
            page.route("https://unpkg.com/**", lambda route: route.abort())
        page.goto(site + address)
        pages.append((page, ignore))
        return page

    yield go
    for page, ignore in pages:
        page.context.close()
        assert [text for text in page.problems if not (ignore and ignore in text)] == []


# Every other website is empty. The map service needs to say where its tiles are, and an empty tile is a map with nothing on it.
def empty_web(route) -> None:
    if route.request.url.endswith("/planet"):
        tiles = {"tilejson": "3.0.0", "tiles": ["https://tiles.openfreemap.org/none/{z}/{x}/{y}.pbf"], "minzoom": 0, "maxzoom": 14}
        route.fulfill(json=tiles, headers={"Access-Control-Allow-Origin": "*"})
    else:
        route.fulfill(body=b"", content_type="text/css" if "font" in route.request.url and "css" in route.request.url else None,
                      headers={"Access-Control-Allow-Origin": "*"})


# Everything the server would ask the web or the database.
@pytest.fixture(autouse=True)
def pretend_records(monkeypatch):
    def look_up(postcode: str) -> PostcodeResult:
        lon, lat = CHESTER if postcode == "CH1 2HU" else NORTH
        return PostcodeResult(postcode=postcode, easting=1, northing=1, lat=lat, lon=lon, local_authority="Cheshire West and Chester")

    monkeypatch.setitem(TEAM_TOOLS, "lookup_postcode", look_up)
    monkeypatch.setattr(api, "around", lambda code: AROUND | {"postcode": code})
    monkeypatch.setattr(api, "nearest", lambda codes: {code: {"postcode": code, "centre": CHESTER, "spots": SPOTS} for code in codes})
    monkeypatch.setattr(api, "town_of", lambda where: where)
    monkeypatch.setattr(api, "for_map", lambda where: {"name": where, "postcode": "", "centre": CHESTER})
    monkeypatch.setattr(api, "campuses", lambda measures: [{"name": "University of Chester", "postcode": "CH1 4BJ", "centre": UNIVERSITY}])
    monkeypatch.setattr(api, "places_to_look", lambda slots: PlacesToLook(
        where=slots.where, students=[Link(title="Student rooms in Chester", url="https://a.example/chester", site="a.example")], areas=[]))


# An AI with prepared answers for the chat. It has none for the writer of the team, so the table must stand alone.
class PretendAI(FakeLLM):
    def with_structured_output(self, shape, **settings):
        if shape not in self.replies:
            raise openai.OpenAIError("nothing prepared")
        return super().with_structured_output(shape, **settings)


# The chat with prepared AI answers. Code decides everything else, as on the real site.
def pretend_ai(monkeypatch, **replies) -> None:
    fake = PretendAI(**replies)
    monkeypatch.setattr(api, "get_llm", lambda **settings: fake)


def rooms(name: str, rent: int, code: str, centre: list[float], facts: list[Fact]) -> Home:
    room = Room(what="Studio", rent=rent, when="", url="https://a.example/studio")
    return Home(name=name, site="a.example", postcode=code, exact=True, centre=centre, rooms=[room], facts=facts)


def send(page, message: str) -> None:
    page.get_by_label("Your message").fill(message)
    page.get_by_label("Your message").press("Enter")


# On a narrow screen nothing may stick out at the side.
def fits_the_screen(page) -> bool:
    return page.evaluate("document.documentElement.scrollWidth <= innerWidth")


# The goal of the whole project: say what you need, and see the rooms that fit in a list and on a map.
@pytest.mark.parametrize("width", (1280, 375))
def test_search_shows_the_homes_on_a_map(visit, monkeypatch, width):
    pretend_ai(monkeypatch, needs=[needs(RENT, STATION, BUS, about_you=["Student"], where="Chester")])
    bus = Fact(rule=3, result="fits", label="Nearest bus stop", value=48, source="NaPTAN")
    near = Fact(rule=2, result="fits", label="Nearest railway station", value=961, source="NaPTAN")
    far = Fact(rule=2, result="misses", label="Nearest railway station", value=1820, source="NaPTAN")
    monkeypatch.setattr(api, "find_homes", lambda llm, slots: HomesFound(
        homes=[rooms("Alexander House", 612, "CH1 2HU", CHESTER, [near, bus]), rooms("Garden Lane", 650, "CH1 4LL", NORTH, [far, bus])],
        fitting=1, left_out=2, cheapest=780, sites=["a.example"]))
    page = visit("/listings", width)
    send(page, "I'm a student looking in Chester, up to £700 a month, a station within 1 km and a bus stop within 400 m")

    expect(page.get_by_role("heading", name="1 building fits what you need in Chester")).to_be_visible()
    expect(page.locator(".homes li")).to_have_count(2)
    expect(page.locator(".homes li").first).to_contain_text("£612 a month")
    expect(page.locator(".homes li").first).to_contain_text("961\u00a0m, Chester. Nearest bus stop: 48\u00a0m, Hoole Way")
    # The map is there, it has finished loading, and it has a pin for both homes and for the university.
    expect(page.locator(".town canvas")).to_be_visible()
    page.wait_for_function("maps.at(-1).map.loaded()")
    expect(page.locator(".pin")).to_have_count(3)
    expect(page.locator(".pin.here")).to_contain_text("University of Chester")
    expect(page.get_by_text("Only the nearest railway station and bus stop are shown, in a straight line, from NaPTAN (DfT).")).to_be_visible()
    # A press on the second home leaves only that one, with its nearest station and bus stop. Nobody asked for shops, so there are none.
    page.get_by_role("button", name="2", exact=True).click()
    expect(page.locator(".pin:not([hidden])")).to_have_count(1)
    expect(page.locator(".spot span")).to_have_text(["961\u00a0mChester station", "48\u00a0mHoole Way bus stop"])
    # Other websites are offered too, and the box is empty and ready for the next message.
    expect(page.get_by_text("More websites to look at")).to_be_visible()
    expect(page.get_by_label("Your message")).to_have_value("")
    assert fits_the_screen(page)


# No rooms is an answer too. The map then shows the postcode itself, with the station they asked for.
def test_search_without_rooms_still_shows_the_place(visit, monkeypatch):
    pretend_ai(monkeypatch, needs=[needs(RENT, STATION, about_you=["Student"], where="CH1 2HU")], listings=[listings(not_listings=["CH1 2HU"])])
    monkeypatch.setattr(api, "for_map", lambda where: {"name": where, "postcode": where, "centre": CHESTER})
    monkeypatch.setattr(api, "campuses", lambda measures: [])
    monkeypatch.setattr(api, "find_homes", lambda llm, slots: HomesFound(homes=[], fitting=0, left_out=0, cheapest=None, sites=["a.example"]))
    page = visit("/listings")
    send(page, "I'm a student, a room near CH1 2HU up to £700 a month, a station within 1 km")
    expect(page.get_by_role("heading", name="I found no student rooms that fit near CH1 2HU")).to_be_visible()
    expect(page.get_by_text("961\u00a0m to the nearest railway station, Chester")).to_be_visible()
    expect(page.locator(".pin.here")).to_have_text("CH1 2HU ")
    expect(page.locator(".town canvas")).to_be_visible()


# Homes that someone pasted are compared in a table and shown on a map. The real team does it, with needs that take no AI.
@pytest.mark.parametrize("width", (1280, 375))
def test_pasted_homes_are_compared(visit, monkeypatch, width):
    homes = [Listing(postcode=code, rent=rent, per="month", bedrooms=1) for code, rent in (("CH1 2HU", 650), ("CH1 4LL", 800))]
    pretend_ai(monkeypatch, needs=[needs(RENT)], listings=[listings(*homes)])
    page = visit("/listings", width)
    send(page, "1 bed CH1 2HU £650 pcm\n1 bed CH1 4LL £800 pcm\nI can pay £700")

    expect(page.get_by_role("heading", name="1 of 2 listings fits all your rules: CH1 2HU.")).to_be_visible()
    expect(page.locator(".compare td")).to_have_count(2)
    expect(page.locator(".compare td").nth(1)).to_contain_text("£800Does not fit")
    expect(page.locator(".pin")).to_have_count(3)  # two homes and the university
    expect(page.locator(".town canvas")).to_be_visible()
    assert fits_the_screen(page)


# Stands in for the agent that answers questions about a place.
class FakeAgent:
    def __init__(self, llm, log):
        self.log = log

    def stream(self, state, stream_mode):
        self.log.run("lookup_postcode", {"postcode": "CH1 2HU"})
        yield {"tools": {"messages": []}}
        yield {"agent": {"messages": [SimpleNamespace(tool_calls=[])], "steps": 1}}
        finding = Finding(claim="Recorded crimes", value=5073, call_id="c1", source="data.police.uk")
        yield {"finalize": {"briefing": Briefing(question=state["question"], postcodes=["CH1 2HU"], findings=[finding],
                                                 summary="There were 5,073 recorded crimes.", caveats=[])}}
        yield {"check_citations": {"citations": []}}


# A question in the chat is answered with its figures, and where they come from.
def test_question_in_the_chat(visit, monkeypatch):
    pretend_ai(monkeypatch, needs=[needs(question="How much recorded crime is there near CH1 2HU?")], listings=[listings(not_listings=["CH1 2HU"])])
    monkeypatch.setattr(api, "build_graph", FakeAgent)
    page = visit("/listings")
    send(page, "How much recorded crime is there near CH1 2HU?")
    expect(page.get_by_text("There were 5,073 recorded crimes.")).to_be_visible()
    page.get_by_text("Where each figure comes from").click()
    expect(page.get_by_text("Source: data.police.uk")).to_be_visible()


# When the AI is not there, the visitor is told, and gets their message back.
def test_chat_without_the_ai(visit, monkeypatch):
    def fail(**settings):
        raise openai.OpenAIError("no key")

    monkeypatch.setattr(api, "get_llm", fail)
    page = visit("/listings", ignore="503")
    send(page, "a room in Leeds")
    expect(page.get_by_text("The OpenAI API key is missing")).to_be_visible()
    expect(page.get_by_label("Your message")).to_have_value("a room in Leeds")


# The front page shows the facts of a postcode beside its map, and answers a question.
@pytest.mark.parametrize("width", (1280, 375))
def test_front_page(visit, monkeypatch, width):
    pretend_ai(monkeypatch)
    monkeypatch.setattr(api, "build_graph", FakeAgent)
    page = visit("/?postcode=CH1+2HU", width)
    expect(page.locator("#place")).to_contain_text("9 grocery stores")
    expect(page.locator("#canvas canvas")).to_be_visible()
    page.wait_for_function("landed")  # the map has reached the postcode and raised its buildings
    page.get_by_label("Your question").fill("How much recorded crime is there near CH1 2HU?")
    page.get_by_role("button", name="Get briefing").click()
    expect(page.locator("#result")).to_contain_text("There were 5,073 recorded crimes.")
    assert fits_the_screen(page)


# The facts and the list of homes must never wait for the map.
def test_pages_without_the_map_library(visit, monkeypatch):
    page = visit("/?postcode=CH1+2HU", ignore="", map_library=False)
    expect(page.locator("#place")).to_contain_text("9 grocery stores")
    assert any("map failed to load" in text for text in page.problems)
    page.problems.clear()

    pretend_ai(monkeypatch, needs=[needs(RENT, about_you=["Student"], where="Chester")])
    monkeypatch.setattr(api, "find_homes", lambda llm, slots: HomesFound(
        homes=[rooms("Alexander House", 612, "CH1 2HU", CHESTER, [])], fitting=1, left_out=0, cheapest=None, sites=["a.example"]))
    page = visit("/listings", map_library=False)
    send(page, "I'm a student looking in Chester, up to £700 a month")
    expect(page.locator(".homes li")).to_have_count(1)
    expect(page.get_by_text("The map could not start in this browser.")).to_be_visible()
    page.problems.clear()


# The opening covers the page for a moment and then goes away by itself.
def test_opening_goes_away(visit):
    page = visit("/", calm=False)
    expect(page.locator(".opening")).to_be_visible()
    expect(page.locator(".opening")).to_have_count(0, timeout=8000)
    expect(page.get_by_role("heading", name="Know the area before you move")).to_be_visible()


# The test page shows the scores from our real result files.
def test_results_page(visit):
    page = visit("/tested")
    saved = json.loads((api.EVALS / "results" / f"v2_agent_v1_3_{api.MODEL}_run1.json").read_text())
    right = sum(record["marks"]["success"] for record in saved["records"].values())
    expect(page.locator("#unseen")).to_contain_text(f"Runs: {right},")
    expect(page.locator("#unseen-verdict")).to_contain_text("The agent passed.")
