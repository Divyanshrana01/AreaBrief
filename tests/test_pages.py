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
from areabrief.graph import plan
from areabrief.graph.plan import Listing, NeedsRead, Rule
from areabrief.graph.team import Fact
from areabrief.homes import Link, PlacesToLook
from areabrief.schemas import Briefing, Finding, ToolError
from areabrief.tools import TEAM_TOOLS, TOOLS
from areabrief.tools.distance import DistanceResult
from areabrief.tools.postcode import PostcodeResult

BROWSER = os.environ.get("TEST_BROWSER", "chrome")
# The two files of the map library. They come from the web once and then serve all tests, so a short hiccup there breaks nothing.
MAP_FILES = dict.fromkeys(f"https://unpkg.com/maplibre-gl@5.24.2/dist/maplibre-gl.{end}" for end in ("js", "css"))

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
        MAP_FILES.update({address: httpx.get(address, timeout=30).raise_for_status() for address in MAP_FILES})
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
            cannot_run(f"{BROWSER} is not installed, or it cannot start here")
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
        # In Firefox the test tool sometimes writes an error of its own helper in this log. That is no fault of our page.
        page.on("console", lambda said: page.problems.append(said.text) if said.type == "error" and "chrome://juggler" not in said.text else None)
        # Our own site and the map library are real. The street map is empty, and there are no fonts from the web.
        page.route(lambda url: not url.startswith((site, "https://unpkg.com/")) and url.startswith("http"), empty_web)
        page.route("https://unpkg.com/**", give_map_library if map_library else lambda route: route.abort())
        page.goto(site + address)
        pages.append((page, ignore))
        return page

    yield go
    for page, ignore in pages:
        page.context.close()
        assert [text for text in page.problems if not (ignore and ignore in text)] == []


def give_map_library(route) -> None:
    file = MAP_FILES[route.request.url]
    route.fulfill(body=file.content, content_type=file.headers["content-type"], headers={"Access-Control-Allow-Origin": "*"})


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

    for tools in (TOOLS, TEAM_TOOLS):
        monkeypatch.setitem(tools, "lookup_postcode", look_up)
    monkeypatch.setattr(api, "spot_of", look_up)
    monkeypatch.setattr(api, "around", lambda code: AROUND | {"postcode": code})
    monkeypatch.setattr(api, "nearest", lambda codes: {code: {"postcode": code, "centre": CHESTER, "spots": SPOTS} for code in codes})
    monkeypatch.setattr(api, "town_of", lambda where: where)
    monkeypatch.setattr(api, "for_map", lambda where: {"name": where, "postcode": "", "centre": CHESTER})
    monkeypatch.setattr(api, "campuses", lambda measures: [{"name": "University of Chester", "postcode": "CH1 4BJ", "centre": UNIVERSITY}])
    monkeypatch.setattr(api, "centre_of", lambda where: None)
    monkeypatch.setattr(api, "fit_map", lambda rules, middle, homes=(): FIT if any(rule.about == "place" for rule in rules) else None)
    monkeypatch.setattr(api, "places_to_look", lambda slots: PlacesToLook(
        where=slots.where, students=[Link(title="Student rooms in Chester", url="https://a.example/chester", site="a.example")], areas=[]))
    monkeypatch.setattr(api, "find_homes", lambda llm, slots: HomesFound(homes=[], fitting=0, left_out=0, cheapest=None, sites=[]))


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


def rooms(name: str, rent: int, code: str, centre: list[float], facts: list[Fact], **more) -> Home:
    room = Room(what="Studio", rent=rent, when="", url="https://a.example/studio")
    return Home(**{"name": name, "site": "a.example", "postcode": code, "exact": True, "centre": centre, "rooms": [room], "facts": facts} | more)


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

    expect(page.get_by_role("heading", name="1 home fits what you need in Chester")).to_be_visible()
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
    whole_search = page.get_by_text("2 more homes do not fit what you need. The cheapest of them is £780 a month.").or_(page.get_by_text("More websites to look at"))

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


# The type of home is a wish, not a wall. So a home of another type is shown too, and so is one that is only a little too dear or
# too far away. The words, in the list and on the map, say which is which.
@pytest.mark.parametrize("width", (1280, 375))
def test_the_type_of_home_is_a_wish(visit, monkeypatch, width):
    pretend_ai(monkeypatch, needs=[needs(RENT, CAMPUS, about_you=["Wants a house"], where="Chester")])

    def facts(metres: int, rent: int = 0) -> list[Fact]:
        dear = [Fact(rule=1, result="misses", label="Rent", value=rent)] if rent else []
        return [*dear, Fact(rule=2, result="fits" if metres <= 700 else "misses", label="University of Chester, CH1 4BJ", value=metres, source="postcodes.io")]

    homes = [rooms("Oak Road", 650, "CH1 2HU", CHESTER, facts(211), type="not given", gap=1.1),
             rooms("Mill Lane", 600, "CH1 4LL", NORTH, facts(300), type="other", gap=1.25),
             rooms("Quay House", 600, "CH1 2HA", CHESTER, facts(712), gap=1.02, exact=False),
             rooms("Park Row", 900, "CH1 2HB", CHESTER, facts(300, rent=900), type="other", gap=1.6, student=True)]
    monkeypatch.setattr(api, "find_homes", lambda llm, slots: HomesFound(
        homes=homes, fitting=1, others=1, wanted="houses", left_out=1, cheapest=990, sites=["a.example"], failed="I could not read the student housing sites just now."))
    page = visit("/listings", width)
    send(page, "a house in Chester up to £700, at most 700 metres from the University of Chester")
    say_yes(page)
    expect(page.get_by_role("heading", name="1 home fits what you need in Chester, and 1 more is another type")).to_be_visible()
    expect(page.get_by_text("I could not read the student housing sites just now.")).to_be_visible()
    lines = page.locator(".homes li")
    expect(page.locator(".homes h3 span")).to_have_text(["Fits, type not given", "Fits, other type", "Nearly fits", "Does not fit"])
    expect(lines.nth(0)).to_contain_text("The advert does not say what type of home it is.")
    # The label has said it, so it is not said again. The last one has two reasons, and both must be there.
    expect(lines.nth(1)).not_to_contain_text("You asked for")
    expect(lines.nth(2)).not_to_contain_text("You asked for houses.")
    expect(lines.nth(3)).to_contain_text("You asked for houses.")
    # The place of this one is known only from its street, so its distance is not exact.
    expect(lines.nth(2)).to_contain_text("about 712\u00a0m to the University of Chester. You asked for at most 700\u00a0m.")
    expect(lines.nth(2)).to_contain_text("a.example. Near CH1 2HA, approximate.")
    expect(lines.nth(3)).to_contain_text("You asked for at most £700 a month.")
    expect(lines.nth(3)).to_contain_text("Student housing, a.example. CH1 2HB.")
    expect(page.get_by_text("1 more home does not fit what you need. It costs £990 a month.")).to_be_visible()
    expect(page.get_by_text("In student housing the rent is often for each person.")).to_be_visible()
    expect(page.locator(".pin", has_text="Fits, other type")).to_have_count(1)
    expect(page.locator(".pin", has_text="Nearly fits")).to_have_count(1)
    assert fits_the_screen(page)


# Homes that nearly fit can take the places of those of another type. The words above the list must then not promise any.
def test_the_headline_counts_what_the_list_shows(visit, monkeypatch):
    pretend_ai(monkeypatch, needs=[needs(RENT, about_you=["Wants a house"], where="Chester"), needs((1, RENT.model_copy(update={"limit": 710})))])
    homes = [rooms("Oak Road", 650, "CH1 2HU", CHESTER, []), rooms("Mill Lane", 720, "CH1 4LL", NORTH, [Fact(rule=1, result="misses", label="Rent", value=720)], gap=1.03)]
    found = HomesFound(homes=homes, fitting=1, others=3, wanted="houses", left_out=0, cheapest=None, sites=["a.example"])
    monkeypatch.setattr(api, "find_homes", lambda llm, slots: found)
    page = visit("/listings")
    send(page, "a house in Chester up to £700")
    say_yes(page)
    expect(page.get_by_role("heading", name="1 home fits what you need in Chester", exact=True)).to_be_visible()
    expect(page.get_by_text("Here are")).to_have_count(0)
    # With one of them in the list, it says how many there are.
    found.homes = [homes[0], rooms("Mill Lane", 600, "CH1 4LL", NORTH, [], type="other", gap=1.25)]
    send(page, "make it £710")
    expect(page.get_by_role("heading", name="1 home fits what you need in Chester, and 3 more are another type")).to_be_visible()
    expect(page.get_by_text("Here are 2 of them.")).to_be_visible()


# One line says how the search went.
def test_the_headline(visit):
    page = visit("/listings")

    def line(here: str = "in Leeds", **found) -> str:
        return page.evaluate("([found, here]) => headline(found, here)", [{"homes": [], "fitting": 0, "others": 0, "wanted": "", "student": False} | found, here])

    best = [{"result": "fits", "type": "right"}, {"result": "fits", "type": "other"}]
    assert line(homes=best, fitting=1) == "1 home fits what you need in Leeds"
    assert line("near LS6 3AB", homes=best, fitting=12) == "12 homes fit what you need near LS6 3AB"
    assert line(homes=best, fitting=2, others=3, wanted="houses") == "2 homes fit what you need in Leeds, and 3 more are another type"
    assert line(homes=best, others=1, wanted="houses") == "I found no houses that fit in Leeds, but 1 other home does"
    assert line(homes=best, others=2, wanted="flats or studio flats") == "I found no flats or studio flats that fit in Leeds, but 2 other homes do"
    assert line(homes=[{"result": "not sure"}]) == "Nothing I found in Leeds surely fits everything"
    assert line(homes=[{"result": "misses"}]) == "Nothing in Leeds fits, but this comes closest"
    assert line(homes=[{"result": "misses"}] * 2, wanted="houses") == "Nothing in Leeds fits, but these come closest"
    # Missing by a little is not the same as "does not fit".
    near = {"result": "misses", "close": True}
    assert line(homes=[near, {"result": "misses", "close": False}]) == "Nothing in Leeds fits fully, but 1 home nearly does"
    assert line("near LS6 3AB", homes=[near, near]) == "Nothing near LS6 3AB fits fully, but 2 homes nearly do"
    assert line(homes=[{"result": "not sure"}, near]) == "Nothing I found in Leeds surely fits everything"
    assert line() == "I found no homes that fit in Leeds"
    assert line(student=True, wanted="rooms") == "I found no student rooms or other homes that fit in Leeds"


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
    # At night the whole map is dark already, so there the difference must be bigger to be seen.
    assert min(inside) > max(outside) * (2 if mode == "night" else 1.2) and max(outside + beyond) - min(outside + beyond) <= 3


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
        "Distance to the nearest railway station: at most 1,000 metres (my choice)", "Quiet street (I cannot check this)"])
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


# Which number to change? The one that lets in the most homes of the type they want: the lowest rent that helps, or a distance.
def test_which_need_to_make_easier(visit):
    page = visit("/listings")
    rules = [RENT.model_dump(), STATION.model_dump(), CAMPUS.model_dump()]

    def home(rent: int = 0, station: int = 0, campus: int = 0, type: str = "right") -> dict:
        return {"type": type, "facts": [{"rule": number, "value": value, "result": "misses"} for number, value in enumerate((rent, station, campus), 1) if value]}

    def offer(*homes: dict, ours: tuple = (), **found) -> tuple | None:
        found = page.evaluate("([found, rules, ours]) => easier(found, rules, ours)", [{"homes": homes, "fitting": 0, "others": 0} | found, rules, list(ours)])
        return found and (found["then"], *found["chips"])

    dear = ("2 of these homes would fit with a rent of up to £725 a month. Do you want to change your budget?", "Up to £725 a month")
    far = ("1 of these homes would fit with at most 800\u00a0m to the University of Chester. Do you want to change it?",
           ["Yes, change it", "Change it to: Distance to the University of Chester at most 800 metres"])
    # The lowest rent that lets in a home is enough. A distance lets in all that are not too far.
    assert offer(home(rent=725), home(rent=725), home(rent=800), home(campus=712)) == dear
    assert offer(home(rent=725), home(campus=712), home(campus=1390), home(campus=1500))[1][1].endswith("at most 1,400 metres")
    # A home of the type they want counts more than two others.
    assert offer(home(rent=725, type="other"), home(rent=725, type="other"), home(campus=712)) == far
    assert offer(home(rent=725, type="other"), home(rent=725, type="other")) == dear
    # Two needs at once are too many to change, and nobody can change what is not a number.
    assert offer(home(rent=725, campus=712)) is None and offer(home()) is None
    # Something fits already. Then their own numbers stay, but a number of mine can still keep homes out.
    assert offer(home(rent=725), home(station=1200), fitting=1) is None
    assert offer(home(rent=725), home(station=1200), fitting=1, ours=(2,)) == (
        "1 of these homes would also fit with at most 1,200\u00a0m to the nearest railway station. The 1,000\u00a0m was my choice. Do you want to change it?",
        ["Yes, change it", "Change it to: Distance to the nearest railway station at most 1,200 metres"])
    # Homes of another type fit already, so more of those would not help.
    assert offer(home(rent=725, type="other"), others=2) is None and offer(home(rent=725), home(rent=725), others=2)[1] == "Up to £725 a month"


# Regular homes are for everyone. Someone who names a university may be a student or not, so nobody is asked. There is only a small offer.
def test_a_university_does_not_make_a_student(visit, monkeypatch):
    ai = pretend_ai(monkeypatch, needs=[needs(RENT, where="Chester"), needs(about_you=["Not a student"], look=True), needs(), needs(RENT, where="Chester")])
    found = HomesFound(homes=[rooms("Oak Road", 650, "CH1 2HU", CHESTER, [])], fitting=1, left_out=0, cheapest=None, sites=["a.example"])
    monkeypatch.setattr(api, "find_homes", lambda llm, slots: found)
    page = visit("/listings")
    send(page, "a home near the University of Chester, up to £700")
    say_yes(page)
    expect(page.get_by_text("Do you want to know more about one of these?")).to_be_visible()
    expect(page.get_by_text("Are you a student?")).to_have_count(0)
    expect(page.get_by_role("button", name="Include student rooms")).to_be_visible()
    # Whoever says that they are not a student does not get the offer again, also not after a new search.
    send(page, "I'm not a student, look again please")
    expect(page.get_by_role("heading", name="1 home fits what you need in Chester")).to_have_count(2)
    page.wait_for_function("!busy")
    expect(page.get_by_role("button", name="Include student rooms")).to_have_count(0)
    # Without any home, the offer comes with an explanation.
    found.homes, found.fitting = [], 0
    page.evaluate("slots.about_you = []")
    page.evaluate("work(async () => finish(document.querySelector('.turn:last-child'), '', [], await run(document.querySelector('.turn:last-child'), 'places')))")
    expect(page.get_by_role("heading", name="I found no homes that fit in Chester")).to_be_visible()
    expect(page.get_by_text("Student housing is only for students. If you are one, I can look there too.")).to_be_visible()
    page.get_by_role("button", name="Include student rooms").click()
    page.wait_for_function("!busy")
    assert "New message:\nI'm a student" in ai.seen[NeedsRead][-1]
    # Without a university, nothing speaks for a student.
    monkeypatch.setattr(api, "campuses", lambda measures: [])
    page = visit("/listings")
    send(page, "a home in Chester up to £700")
    say_yes(page)
    expect(page.get_by_role("heading", name="I found no homes that fit in Chester")).to_be_visible()
    page.wait_for_function("!busy")
    expect(page.get_by_role("button", name="Include student rooms")).to_have_count(0)


# They said where they study, but not that they want to live near it. One press makes that a need, and then the offer is gone.
def test_offer_of_homes_near_their_university(visit, monkeypatch):
    near = STATION.model_copy(update={"measure": "Distance to the University of Chester", "limit": 2000})
    ai = pretend_ai(monkeypatch, needs=[needs(RENT, where="Chester", about_you=["Student"]), needs(near)])
    monkeypatch.setattr(api, "find_homes", lambda llm, slots: HomesFound(
        homes=[rooms("Oak Road", 650, "CH1 2HU", CHESTER, [])], fitting=1, left_out=0, cheapest=None, sites=["a.example"]))
    page = visit("/listings", 375)
    send(page, "I'm going to the University of Chester, up to £700")
    expect(page.locator(".card li").nth(1)).to_have_text("Student at the University of Chester")
    say_yes(page)
    expect(page.locator(".pin.here")).to_have_text("University of Chester")
    offer = page.get_by_role("button", name="Only homes near the university")
    expect(offer).to_be_visible()
    assert fits_the_screen(page)
    offer.click()
    expect(page.locator(".you").last).to_have_text("Within 2 km of the University of Chester")
    expect(page.get_by_role("heading", name="1 home fits what you need in Chester")).to_have_count(2)
    page.wait_for_function("!busy")
    assert "Within 2 km of the University of Chester" in ai.seen[NeedsRead][-1]
    expect(offer).to_have_count(0)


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
    expect(page.get_by_role("heading", name="I found no student rooms or other homes that fit near CH1 2HU")).to_be_visible()
    expect(page.get_by_text("961\u00a0m to the nearest railway station, Chester")).to_be_visible()
    expect(page.locator(".pin.here")).to_have_text("CH1 2HU ")
    expect(page.locator(".town canvas")).to_be_visible()


# "York or Leeds, either is fine." Without homes the map still shows both, and nothing says that it could not find them.
def test_two_places_are_both_on_the_map(visit, monkeypatch):
    pretend_ai(monkeypatch, needs=[needs(RENT, where="CH1 2HU or York")], listings=[listings(not_listings=["CH1 2HU"])])
    spots = {"York": {"name": "York", "postcode": "", "centre": NORTH}, "CH1 2HU": {"name": "CH1 2HU", "postcode": "CH1 2HU", "centre": CHESTER}}
    monkeypatch.setattr(api, "for_map", spots.get)
    monkeypatch.setattr(api, "campuses", lambda measures: [])
    page = visit("/listings")
    send(page, "a home near CH1 2HU or in York, up to £700 a month")
    say_yes(page)
    expect(page.get_by_role("heading", name="I found no homes that fit in CH1 2HU or York")).to_be_visible()
    expect(page.locator(".pin.here")).to_have_count(2)
    assert sorted(page.locator(".pin.here").all_text_contents()) == ["CH1 2HU ", "York "]
    expect(page.get_by_text("I could not find")).to_have_count(0)


# "I found no websites" is only true after a search that worked. Without a web search the page must say that instead.
def test_no_web_search_is_not_the_same_as_no_websites(visit, monkeypatch):
    def used_up(slots):
        raise RuntimeError("The web search limit is reached.")

    pretend_ai(monkeypatch, needs=[needs(RENT, where="Chester")])
    page = visit("/listings", ignore="503")
    monkeypatch.setattr(api, "places_to_look", lambda slots: PlacesToLook(where=slots.where, students=[], areas=[]))
    send(page, "homes in Chester up to £700 a month")
    say_yes(page)
    expect(page.get_by_text("I found no websites with homes in Chester.")).to_be_visible()
    page.reload()
    monkeypatch.setattr(api, "places_to_look", used_up)
    pretend_ai(monkeypatch, needs=[needs(RENT, where="Chester")])
    send(page, "homes in Chester up to £700 a month")
    say_yes(page)
    expect(page.get_by_text("I could not look for more websites. The web search limit is reached.")).to_be_visible()
    expect(page.get_by_text("I found no websites")).to_have_count(0)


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


# What homes usually cost in two places: each has its own answer above the official figure, and where it comes from is small.
@pytest.mark.parametrize("width", (1280, 375))
def test_usual_rents_of_two_places(visit, monkeypatch, width):
    asked = []
    texts = ["York: £1,012 a month for a flat\nThe middle of 24 homes in York: half cost less, half more. From a.example.", "Too few adverts in Atlantis to say what is usual."]
    monkeypatch.setattr(api, "advert_rents", lambda llm, where, bedrooms: asked.append((llm, where, bedrooms)) or (texts, "I could not find Atlantis on the map."))
    monkeypatch.setattr(plan, "rents_near", lambda where, bedrooms: "Official average for all of York: £1,105 a month.")
    fake = pretend_ai(monkeypatch, needs=[needs(rents_in="York or Atlantis"), needs(about_you=["Student"]), needs(rents_in="York", rents_beds=1)], listings=[listings()] * 3)
    page = visit("/listings", width=width)
    send(page, "what do flats cost in York or Atlantis?")
    expect(page.locator(".answer")).to_have_text(["York: £1,012 a month for a flat", "Too few adverts in Atlantis to say what is usual."])
    note = page.get_by_text("The middle of 24 homes in York")
    assert note.evaluate("one => parseFloat(getComputedStyle(one).fontSize)") < page.locator(".answer").first.evaluate("one => parseFloat(getComputedStyle(one).fontSize)")
    expect(page.get_by_text("I could not find Atlantis on the map.")).to_be_visible()
    assert note.bounding_box()["y"] < page.get_by_text("Official average for all of York").bounding_box()["y"] and fits_the_screen(page)
    # Only a student needs the AI, because only the pages of student housing are in free text. The form tells the server.
    send(page, "I'm a student")
    expect(page.get_by_text("Got it: Student.")).to_be_visible()
    send(page, "and for a 1 bed in York?")
    expect(page.locator(".answer")).to_have_count(4)
    assert asked == [(None, "York or Atlantis", None), (fake, "York", 1)]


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
