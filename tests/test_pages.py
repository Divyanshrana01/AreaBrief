# Opens our real pages in a real browser and uses them like a visitor. The other page tests only read the files, so they
# stay green when a map is gone. Our server is the real one. Only the AI, the web and the records are pretend here, so
# this costs nothing and gives the same answers every time.
# It needs Google Chrome, and the internet for the map library. Without them these tests are skipped, but never on GitHub.
# To use another browser: TEST_BROWSER=firefox uv run pytest tests/test_pages.py
import base64
import json
import os
from types import SimpleNamespace

import httpx
import openai
import pytest
from playwright.sync_api import Error, expect, sync_playwright
from test_plan import FakeLLM, listings, needs

from areabrief import api, fit
from areabrief.adverts import Home, HomesFound, Room
from areabrief.around import to_lon_lat
from areabrief.fit import FitMap
from areabrief.graph.plan import Listing, NeedsRead, Rule
from areabrief.graph.team import Fact
from areabrief.homes import Link, PlacesToLook
from areabrief.schemas import Briefing, Finding, ToolError
from areabrief.tools import TEAM_TOOLS
from areabrief.tools.distance import DistanceResult
from areabrief.tools.postcode import PostcodeResult

BROWSER = os.environ.get("TEST_BROWSER", "chrome")
MAP_LIBRARY = "https://unpkg.com/maplibre-gl@5.24.2/dist/maplibre-gl.js"

RENT = Rule(about="rent", measure="Rent", compare="at most", limit=700, unit="£ a month")
STATION = Rule(about="place", measure="Distance to the nearest railway station", compare="at most", limit=1000, unit="metres")
BUS = STATION.model_copy(update={"measure": "Distance to the nearest bus stop", "limit": 400})
CAMPUS = STATION.model_copy(update={"measure": "Distance to the University of Chester", "limit": 700})
SHOPS = Rule(about="place", measure="Number of grocery stores within 1000 metres", compare="at least", limit=3, unit="")
CHESTER, NORTH, UNIVERSITY = [-2.8921, 53.1924], [-2.8915, 53.1967], [-2.8993, 53.2003]
SPOTS = [{"kind": "store", "name": "Tesco Chester", "metres": 162, "centre": [-2.8914, 53.1910]},
         {"kind": "station", "name": "Chester Rail Station", "metres": 961, "centre": [-2.8796, 53.1967]},
         {"kind": "bus", "name": "Hoole Way", "metres": 48, "centre": [-2.8917, 53.1927]}]
# Where the needs nearby are met: a small bright part in the middle of the map.
FIT = FitMap(words="at most 1,000 m to the nearest railway station", reach_km=4, rows=["0000", "0110", "0110", "0000"],
             corners=[[-2.95, 53.23], [-2.83, 53.23], [-2.83, 53.16], [-2.95, 53.16]], bright=[[-2.92, 53.177], [-2.86, 53.213]])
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


@pytest.fixture(scope="module")
def browser():
    try:
        httpx.head(MAP_LIBRARY, timeout=10).raise_for_status()
    except httpx.HTTPError:
        cannot_run("the map library cannot be reached")
    with sync_playwright() as play:
        try:
            # A computer without a graphics card can still draw the maps, only slower.
            if BROWSER in ("chrome", "chromium"):
                started = play.chromium.launch(channel="chrome" if BROWSER == "chrome" else None, args=["--enable-unsafe-swiftshader"])
            else:
                started = getattr(play, BROWSER).launch()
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
    monkeypatch.setattr(api, "centre_of", lambda where: None)
    monkeypatch.setattr(api, "fit_map", lambda rules, middle, homes=(): FIT if any(rule.about == "place" for rule in rules) else None)
    monkeypatch.setattr(api, "places_to_look", lambda slots: PlacesToLook(
        where=slots.where, students=[Link(title="Student rooms in Chester", url="https://a.example/chester", site="a.example")], areas=[]))


# An AI with prepared answers for the chat. It has none for the writer of the team, so the table must stand alone.
class PretendAI(FakeLLM):
    def with_structured_output(self, shape, **settings):
        if shape not in self.replies:
            raise openai.OpenAIError("nothing prepared")
        return super().with_structured_output(shape, **settings)


# The chat with prepared AI answers. Code decides everything else, as on the real site.
def pretend_ai(monkeypatch, **replies) -> PretendAI:
    fake = PretendAI(**replies)
    monkeypatch.setattr(api, "get_llm", lambda **settings: fake)
    return fake


def rooms(name: str, rent: int, code: str, centre: list[float], facts: list[Fact]) -> Home:
    room = Room(what="Studio", rent=rent, when="", url="https://a.example/studio")
    return Home(name=name, site="a.example", postcode=code, exact=True, centre=centre, rooms=[room], facts=facts)


def send(page, message: str) -> None:
    page.get_by_label("Your message").fill(message)
    page.get_by_label("Your message").press("Enter")


# Say yes to the card that comes before the first search.
def say_yes(page) -> None:
    page.get_by_role("button", name="Search").click()


# How bright some places on the newest map are, from 0 to 255. It reads the colours from a picture of the screen.
def brightness(page, *centres: list[float]) -> list[int]:
    picture = base64.b64encode(page.locator(".town canvas").last.screenshot()).decode()
    return page.evaluate("""async ([picture, centres]) => {
        const image = new Image();
        image.src = "data:image/png;base64," + picture;
        await image.decode();
        const {map} = maps.at(-1), pen = document.createElement("canvas").getContext("2d");
        [pen.canvas.width, pen.canvas.height] = [image.width, image.height];
        pen.drawImage(image, 0, 0);
        const times = image.width / map.getCanvas().clientWidth;
        return centres.map(centre => {
            const {x, y} = map.project(centre);
            return Math.round(pen.getImageData(x * times, y * times, 1, 1).data.slice(0, 3).reduce((sum, one) => sum + one) / 3);
        });
    }""", [picture, centres])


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
    say_yes(page)

    expect(page.get_by_role("heading", name="1 building fits what you need in Chester")).to_be_visible()
    expect(page.locator(".homes li")).to_have_count(2)
    expect(page.locator(".homes li").first).to_contain_text("£612 a month")
    # Every need has a line of its own that starts with the figure. A need that is missed also says what was asked.
    expect(page.locator(".homes li").first).to_contain_text("961\u00a0m to the nearest railway station, Chester")
    expect(page.locator(".homes li").first).to_contain_text("48\u00a0m to the nearest bus stop, Hoole Way")
    expect(page.locator(".homes li").first).not_to_contain_text("asked for")
    expect(page.locator(".homes li").nth(1)).to_contain_text("1,820\u00a0m to the nearest railway station. You asked for at most 1,000\u00a0m.")
    expect(page.get_by_text("Distances are straight lines, so the way on foot is longer.")).to_be_visible()
    # The map is there, it has finished loading, and it has a pin for both homes and for the university.
    expect(page.locator(".town canvas")).to_be_visible()
    page.wait_for_function("maps.at(-1).map.loaded()")
    expect(page.locator(".pin")).to_have_count(3)
    expect(page.locator(".pin.here")).to_contain_text("University of Chester")
    expect(page.get_by_text("Only the nearest railway station and bus stop are shown, in a straight line, from NaPTAN (DfT).")).to_be_visible()
    # The part of the town that fits stays bright, and the words say what that means.
    expect(page.get_by_text("The bright part of this map fits what you need nearby: at most 1,000 m to the nearest railway station.")).to_be_visible()
    # Other websites are offered too.
    expect(page.get_by_text("More websites to look at")).to_be_visible()
    # A press on the second home leaves only that one, with its nearest station and bus stop. Nobody asked for shops, so there are none.
    page.get_by_role("button", name="2", exact=True).click()
    expect(page.locator(".pin:not([hidden])")).to_have_count(1)
    expect(page.locator(".spot span")).to_have_text(["961\u00a0mChester station", "48\u00a0mHoole Way bus stop"])
    # The box is empty and ready for the next message.
    expect(page.get_by_label("Your message")).to_have_value("")
    assert fits_the_screen(page)


# The numbers above the map also decide what the list shows: one home with its links, or all of them.
def test_a_number_shows_only_that_home(visit, monkeypatch):
    pretend_ai(monkeypatch, needs=[needs(RENT, about_you=["Student"], where="Chester")])
    homes = [rooms("Alexander House", 600, "CH1 2HU", CHESTER, []), rooms("Garden Lane", 610, "", None, []),
             rooms("Hoole House", 620, "CH1 4LL", NORTH, []), rooms("Hoole Court", 630, "CH1 4LL", NORTH, [])]
    names = [home.name for home in homes]
    monkeypatch.setattr(api, "find_homes", lambda llm, slots: HomesFound(homes=homes, fitting=4, left_out=2, cheapest=780, sites=["a.example"]))
    page = visit("/listings")
    send(page, "I'm a student looking in Chester, up to £700 a month")
    say_yes(page)
    # Two homes in one postcode share a button. The second home is not on the map, but it can be chosen too.
    expect(page.locator(".stops button")).to_have_text(["Show all", "1", "2", "3, 4", "University of Chester"])
    whole_search = page.get_by_text("2 more rooms cost too much").or_(page.get_by_text("More websites to look at"))

    def shows(*numbers: int) -> None:
        for number, name in enumerate(names, 1):
            expect(page.get_by_role("heading", name=f"{number}. {name}")).to_be_visible(visible=number in numbers)
        expect(page.locator(".homes a:visible")).to_have_count(len(numbers))
        expect(whole_search.locator("visible=true")).to_have_count(2 if len(numbers) == 4 else 0)
        expect(page.get_by_text("Check before you pay.").first).to_be_visible()

    def press(name: str) -> None:
        page.locator(".stops").get_by_role("button", name=name, exact=True).click()

    def above_the_map() -> bool:
        return page.locator(".homes").bounding_box()["y"] < page.locator(".town").bounding_box()["y"]

    shows(1, 2, 3, 4)
    assert not above_the_map()
    press("1")
    shows(1)
    assert above_the_map()
    # The home and the map are on the screen together, so nobody has to look for it below the map.
    expect(page.get_by_role("heading", name="1. Alexander House")).to_be_in_viewport(ratio=1)
    expect(page.locator(".town canvas")).to_be_in_viewport(ratio=.8)
    press("2")
    shows(2)
    expect(page.locator(".pin:not([hidden])")).to_have_count(3)  # nothing to point at, so the whole map stays
    press("3, 4")
    shows(3, 4)
    # Their own place is there to compare the homes with, so all of them stay.
    press("University of Chester")
    shows(1, 2, 3, 4)
    # A pin does the same as its button.
    page.locator(".pin", has_text="Alexander").or_(page.locator(".pin").filter(has=page.locator("b", has_text="1"))).first.dispatch_event("click")
    shows(1)
    press("Show all")
    shows(1, 2, 3, 4)
    assert not above_the_map()
    # With three newer maps this one is put away, and its buttons with it. Then nothing may stay hidden.
    press("1")
    page.evaluate("""() => { for (let i = 0; i < 3; i++) tryTown(document.body.appendChild(el("div")), [], {}, [{name: "Hull", centre: [-0.33, 53.74]}]); }""")
    expect(page.get_by_role("button", name="Show this map again")).to_be_visible()
    shows(1, 2, 3, 4)


# "Is number 1 really within 700 m of my university?" The list says how far it is, and the map shows both places with that distance.
@pytest.mark.parametrize("width", (1280, 375))
def test_how_far_a_home_is_from_the_university(visit, monkeypatch, width):
    pretend_ai(monkeypatch, needs=[needs(STATION, CAMPUS, SHOPS, about_you=["Student"], where="Chester")])

    def around(station: int, university: int, shops: int) -> list[Fact]:
        return [Fact(rule=1, result="fits", label="Nearest railway station", value=station, source="NaPTAN"),
                Fact(rule=2, result="fits" if university <= 700 else "misses", label="University of Chester, CH1 4BJ", value=university, source="postcodes.io"),
                Fact(rule=3, result="fits" if shops >= 3 else "misses", label="Grocery stores within 1,000 metres", value=shops, source="Geolytix")]

    homes = [rooms("Walpole Street", 600, "CH1 2HU", CHESTER, around(961, 211, 4)), rooms("Hoole House", 620, "CH1 4LL", NORTH, around(405, 1152, 1))]
    monkeypatch.setattr(api, "find_homes", lambda llm, slots: HomesFound(homes=homes, fitting=1, left_out=0, cheapest=None, sites=["a.example"]))
    page = visit("/listings", width)
    send(page, "I'm a student, a house within 700 metres of the University of Chester and 1 km of a station, and some shops")
    say_yes(page)
    expect(page.locator(".homes li").first).to_contain_text("211\u00a0m to the University of Chester")
    expect(page.locator(".homes li").first).to_contain_text("4 grocery stores within 1000 metres")
    expect(page.locator(".homes li").nth(1)).to_contain_text("1,152\u00a0m to the University of Chester. You asked for at most 700\u00a0m.")
    # Nobody said how many "some shops" are. So that number is mine, and I do not say that they asked for it.
    expect(page.locator(".homes li").nth(1)).to_contain_text("1 grocery store within 1000 metres. I looked for at least 3.")
    # A bar on the map shows how long some metres are.
    expect(page.locator(".maplibregl-ctrl-scale")).to_contain_text("m")
    flag = page.locator(".pin.here")
    expect(flag).to_have_text("University of Chester")
    for number, metres in (("1", "211"), ("2", "1,152")):
        page.get_by_role("button", name=number, exact=True).click()
        page.wait_for_function("!maps.at(-1).map.isMoving()")
        expect(page.locator(".pin:not([hidden])")).to_have_count(2)
        expect(flag).to_have_text(f"University of Chester {metres}\u00a0m away")
        for pin in page.locator(".pin:not([hidden])").all():
            expect(pin).to_be_in_viewport(ratio=1)
    page.get_by_role("button", name="Show all").click()
    expect(flag).to_have_text("University of Chester")
    assert fits_the_screen(page)


# The part that does not fit is darker, by day and by night, also outside of the square that we checked.
# There is one station in the middle, so the edge must lie 1,000 metres from it on every side.
@pytest.mark.parametrize("mode", ("day", "night"))
def test_the_rest_of_the_map_is_in_the_shade(visit, monkeypatch, mode):
    here = PostcodeResult(postcode="CH1 2HU", easting=340494, northing=366521, lat=CHESTER[1], lon=CHESTER[0], local_authority="Chester")
    monkeypatch.setattr(fit, "places_in", lambda kind, *box: [(here.easting, here.northing)])
    monkeypatch.setattr(api, "fit_map", lambda rules, middle, homes=(): fit.fit_map(rules, here))
    monkeypatch.setattr(api, "campuses", lambda measures: [])  # its flag would hide a part of the edge
    pretend_ai(monkeypatch, needs=[needs(STATION, where="Chester")])
    page = visit("/listings")
    page.evaluate("mode => wear(mode)", mode)
    send(page, "Chester, a station within 1 km")
    say_yes(page)
    expect(page.get_by_text("The bright part of this map fits")).to_be_visible()
    expect(page.get_by_text("I checked up to 5 km from the middle.")).to_be_visible()
    page.wait_for_function("maps.at(-1)?.map.loaded()")

    def seen_at(metres: int, zoom: float) -> list[int]:
        page.evaluate("([center, zoom]) => maps.at(-1).map.jumpTo({center, zoom})", [CHESTER, zoom])
        page.wait_for_function("maps.at(-1).map.loaded()")
        around = [(metres, 0), (0, metres), (-metres, 0), (0, -metres)]
        return brightness(page, *(to_lon_lat(CHESTER[1], CHESTER[0], x, y) for x, y in around))

    inside, outside, beyond = seen_at(930, 13), seen_at(1070, 13), seen_at(5500, 10)[:1]
    assert min(inside) > max(outside) * 1.2 and max(outside + beyond) - min(outside + beyond) <= 3


# Before the first search, a card shows what we understood, and only that. It searches after a yes, pressed or typed.
def test_the_first_search_waits_for_a_yes(visit, monkeypatch):
    dearer, searches = RENT.model_copy(update={"limit": 750}), []
    ai = pretend_ai(monkeypatch, needs=[
        needs(RENT, STATION, about_you=["Student"], where="Chester", cannot_check=["Quiet street"]), needs((1, dearer)), needs((1, RENT))])

    def find(llm, slots):
        searches.append(slots.rules[0].limit)
        return HomesFound(homes=[], fitting=0, left_out=0, cheapest=None, sites=["a.example"])

    monkeypatch.setattr(api, "find_homes", find)
    page = visit("/listings", 375)
    send(page, "I'm a student looking in Chester, up to £700 a month, near a station, on a quiet street")
    card = page.locator(".card").last
    expect(card.get_by_role("heading", name="Shall I search with this?")).to_be_visible()
    expect(card.locator("li")).to_have_text(["To rent in Chester", "Student", "Rent: at most £700 a month",
        "Distance to the nearest railway station: at most 1,000 metres (my choice)", "Quiet street (I have no data for this)"])
    expect(page.get_by_text("Got it")).to_have_count(0)  # the card says it already
    assert fits_the_screen(page)

    # "Change something" leads to the message box. The change gives a new card, and the old one can no longer be pressed.
    card.get_by_role("button", name="Change something").click()
    expect(page.get_by_label("Your message")).to_be_focused()
    send(page, "750")
    expect(page.locator(".card").last).to_contain_text("Rent: at most £750 a month")
    expect(page.get_by_role("button", name="Search")).to_have_count(1)
    assert searches == []

    # A typed yes needs no AI. After that, a change searches at once.
    send(page, "Yes please")
    expect(page.get_by_text("More websites to look at").or_(page.get_by_role("heading", name="Places to look in Chester"))).to_be_visible()
    assert searches == [750] and len(ai.seen[NeedsRead]) == 2
    send(page, "no, 700")
    page.wait_for_function("!busy")
    assert searches == [750, 700]
    expect(page.locator(".card")).to_have_count(2)


# One need can be the only thing that keeps homes out. If the number was our choice, or if nothing fits, offer another one.
def test_offers_an_easier_need(visit, monkeypatch):
    def fact(metres: int) -> Fact:
        return Fact(rule=2, result="fits" if metres <= 1000 else "misses", label="Nearest railway station", value=metres, source="NaPTAN")

    ai = pretend_ai(monkeypatch, needs=[needs(RENT, STATION, about_you=["Student"], where="Chester"), needs(about_you=["No car"])])
    homes = [rooms(f"House {metres}", 612, "CH1 2HU", CHESTER, [fact(metres)]) for metres in (961, 1152, 1331, 4800)]
    monkeypatch.setattr(api, "find_homes", lambda llm, slots: HomesFound(homes=homes, fitting=1, left_out=0, cheapest=None, sites=["a.example"]))
    page = visit("/listings")
    send(page, "I'm a student looking in Chester, up to £700 a month, near a station")
    say_yes(page)
    # The one that is nearly 5 km away is not "near" any more, so it does not count.
    expect(page.get_by_text("2 of these homes would also fit with at most 1,400\u00a0m to the nearest railway station. The 1,000\u00a0m was my choice.")).to_be_visible()
    page.get_by_role("button", name="Yes, change it").click()
    page.wait_for_function("!busy")
    assert "New message:\nChange it to: Distance to the nearest railway station at most 1,400 metres" in ai.seen[NeedsRead][-1]


# The sites with rooms are for students only. Someone who names a university may be one, so they are asked.
def test_asks_if_they_are_a_student(visit, monkeypatch):
    pretend_ai(monkeypatch, needs=[needs(RENT, where="Chester"), needs(about_you=["Not a student"])])
    page = visit("/listings")
    send(page, "a room near the University of Chester, up to £700")
    say_yes(page)
    expect(page.get_by_text("Are you a student?")).to_be_visible()
    expect(page.get_by_role("button", name="Yes, I'm a student")).to_be_visible()
    # Nobody is asked twice.
    send(page, "no, look again please")
    page.wait_for_function("!busy")
    expect(page.locator(".turn").last).not_to_contain_text("Are you a student?")


# No rooms is an answer too. The map then shows the postcode itself, with the station they asked for.
def test_search_without_rooms_still_shows_the_place(visit, monkeypatch):
    pretend_ai(monkeypatch, needs=[needs(RENT, STATION, about_you=["Student"], where="CH1 2HU")], listings=[listings(not_listings=["CH1 2HU"])])
    monkeypatch.setattr(api, "for_map", lambda where: {"name": where, "postcode": where, "centre": CHESTER})
    monkeypatch.setattr(api, "campuses", lambda measures: [])
    monkeypatch.setattr(api, "find_homes", lambda llm, slots: HomesFound(homes=[], fitting=0, left_out=0, cheapest=None, sites=["a.example"]))
    page = visit("/listings")
    send(page, "I'm a student, a room near CH1 2HU up to £700 a month, a station within 1 km")
    expect(page.locator(".card li").first).to_have_text("To rent near CH1 2HU")
    say_yes(page)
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


# Stands in for the agent when the question is how far a university is.
class FarAgent(FakeAgent):
    def stream(self, state, stream_mode):
        self.log.tools = {"distance_to": lambda postcode, place: DistanceResult(postcode=postcode, place=f"{place}, CH1 4BJ", distance_m=211, source="postcodes.io")}
        self.log.run("distance_to", {"postcode": "CH1 2HU", "place": "University of Chester"})
        yield {"tools": {"messages": []}}
        yield {"agent": {"messages": [SimpleNamespace(tool_calls=[])], "steps": 1}}
        yield {"finalize": {"briefing": Briefing(question=state["question"], postcodes=["CH1 2HU"], findings=[], caveats=[],
                                                 summary="CH1 2HU is 211 m from the University of Chester.")}}
        yield {"check_citations": {"citations": []}}


# An answer about a distance shows both ends of it on the map.
def test_question_about_a_distance(visit, monkeypatch):
    pretend_ai(monkeypatch, needs=[needs(question="How far is CH1 2HU from the University of Chester?")], listings=[listings(not_listings=["CH1 2HU"])])
    monkeypatch.setattr(api, "build_graph", FarAgent)
    page = visit("/listings")
    send(page, "how far is CH1 2HU from the uni of chester")
    expect(page.get_by_text("CH1 2HU is 211 m from the University of Chester.")).to_be_visible()
    expect(page.locator(".pin.here b")).to_have_text(["University of Chester", "CH1 2HU"])


# A postcode that does not exist leads nowhere, so there are no links and no ideas for it.
@pytest.mark.parametrize("others", ([], ["CH1 4LL"]))
def test_question_about_no_real_postcode(visit, monkeypatch, others):
    class Lost(FakeAgent):
        def stream(self, state, stream_mode):
            self.log.tools = {"lookup_postcode": lambda postcode: ToolError(error="no such postcode")}
            for change in super().stream(state, stream_mode):
                if briefing := change.get("finalize", {}).get("briefing"):
                    change = {"finalize": {"briefing": briefing.model_copy(update={
                        "postcodes": [*others, "CH1 2HU"], "findings": [], "clarification": "We could not find CH1 2HU."})}}
                yield change

    codes = [*others, "CH1 2HU"]
    pretend_ai(monkeypatch, needs=[needs(question=f"How far is the station from {' and '.join(codes)}?")], listings=[listings(not_listings=codes)])
    monkeypatch.setattr(api, "build_graph", Lost)
    monkeypatch.setattr(api, "campuses", lambda measures: [])
    page = visit("/listings")
    send(page, f"how far is the station from {' and '.join(codes)}")
    expect(page.get_by_text("We could not find CH1 2HU.")).to_be_visible()
    page.wait_for_function("!busy")
    # A second postcode that does exist keeps its map and its suggestions.
    expect(page.get_by_role("link", name="3D map")).to_have_count(len(others))
    expect(page.locator(".turn").last.get_by_role("button")).to_have_count(2 * len(others))


# A search that found only websites also draws where the needs nearby are met. When such a need changes, the websites are
# still the right ones, but the map is not.
def test_the_map_follows_a_changed_distance(visit, monkeypatch):
    nearer, nearest, looked, searches = CAMPUS.model_copy(update={"limit": 500}), CAMPUS.model_copy(update={"limit": 300}), [], []
    crime = Rule(about="place", measure="Recorded crimes in the latest 12 months", compare="at most", limit=3000, unit="")
    pretend_ai(monkeypatch, needs=[needs(RENT, CAMPUS, where="Chester"), needs((2, nearer)), needs(about_you=["No car"]), needs(crime), needs((2, nearest))])
    monkeypatch.setattr(api, "fit_map", lambda rules, middle, homes=(): looked.append(rules) or FIT.model_copy(
        update={"words": f"at most {rules[1].limit:g} m to the University of Chester"}))
    monkeypatch.setattr(api, "places_to_look", lambda slots: searches.append(slots) or PlacesToLook(
        where=slots.where, students=[], areas=[Link(title="Homes in Chester", url="https://a.example/chester", site="a.example")]))
    page = visit("/listings")
    send(page, "a home in Chester up to £700, at most 700 metres from the University of Chester")
    say_yes(page)
    expect(page.get_by_text("fits what you need nearby: at most 700 m")).to_be_visible()
    page.wait_for_function("!busy")
    send(page, "what if I say 500 metres then")
    expect(page.get_by_text("fits what you need nearby: at most 500 m")).to_be_visible()
    page.wait_for_function("!busy")
    # Something else that changes does not need another map.
    send(page, "I have no car")
    page.wait_for_function("!busy")
    expect(page.locator(".town")).to_have_count(2)
    assert len(looked) == 2
    # The map cannot show crime, so it would be the same map once more.
    send(page, "and at most 3000 crimes a year")
    page.wait_for_function("!busy")
    expect(page.locator(".town")).to_have_count(2)
    assert len(looked) == 3
    # Without websites on the screen there was no search to go on with.
    page.evaluate("seen = ''")
    send(page, "300 metres would be perfect")
    page.wait_for_function("!busy")
    expect(page.locator(".town")).to_have_count(2)
    assert len(looked) == 3 and len(searches) == 1


# The server takes only so many letters of earlier results and answers. The newest must be among them.
def test_the_newest_answer_is_remembered(visit, monkeypatch):
    pretend_ai(monkeypatch, needs=[needs()])
    page = visit("/listings")
    for shown in (100, 7990, 9000):
        page.evaluate("shown => { seen = 'r'.repeat(shown); told = 'a'.repeat(7000) + 'newest'; }", shown)
        with page.expect_request("**/chat") as asked:
            send(page, "hello")
        remembered = json.loads(asked.value.post_data)["seen"]
        assert len(remembered) <= 8000 and remembered.startswith("r" * min(shown, 8000)) and (shown > 7990 or remembered.endswith("newest"))
        page.wait_for_function("!busy")


# The AI likes long dashes, and so do the titles of other websites. On our pages they are commas.
def test_no_long_dashes(visit):
    page = visit("/listings")
    texts = page.evaluate("""() => ["Got it\u20142 km works.", "Done \u2014 no station.", "2021 \u2013 2025", 7, "<b>5 km</b>"].map(text => el("p", text).textContent)""")
    assert texts == ["Got it, 2 km works.", "Done, no station.", "2021 \u2013 2025", "7", "<b>5 km</b>"]


# The page cuts what it remembers of a long chat, and that can leave half an emoji. The next message must still go through.
def test_half_an_emoji_does_not_stop_the_chat(visit, monkeypatch):
    pretend_ai(monkeypatch, needs=[needs()])
    page = visit("/listings")
    sent = """async () => (await post("/chat", {message: "hi \\u{1F600}", history: "\\u{1F600}".slice(1), slots: {about_you: ["\\u{1F600}".slice(0, 1)]}})).status"""
    assert page.evaluate(sent) == 200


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
    say_yes(page)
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
