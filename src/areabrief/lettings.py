# Reads the lists of some letting agents: regular homes to rent, for students and for everyone else.
# Each site writes its list in one fixed form, so code can copy the homes out. That is free, exact and quick, and needs no AI.
# We use only what a visitor sees, or what a site publishes for other programs, and show facts and a link, never their text or pictures.
import logging
import re
from collections.abc import Iterable
from html.parser import HTMLParser
from math import ceil
from typing import NamedTuple
from urllib.parse import urljoin

# Threads that still know which visitor they work for, so today's limits count for the right one.
from langchain_core.runnables.config import ContextThreadPoolExecutor

from areabrief import limits
from areabrief.cache import get_or_fetch
from areabrief.graph.baseline_b import find_postcodes
from areabrief.graph.plan import monthly
from areabrief.homes import site_of
from areabrief.http import get_page
from areabrief.whereabouts import telling

logger = logging.getLogger(__name__)

CACHE_TTL_SECONDS = 24 * 60 * 60
# How many pages of one list to open at most, and how many at the same time, so that no site gets a burst of questions.
MOST_PAGES = 6
AT_ONCE = 3


# One home from such a list. It has the same names as a home on a student site, so both can be handled alike.
class LetHome(NamedTuple):
    site: str
    building: str  # the address as the site shows it, like "Quay 5, Ordsall Lane, Salford"
    postcode: str  # in full if the site gives it, or else its first half, like "M5"
    kind: str  # "room", "studio", "flat" or "house". Empty if the list does not say
    bedrooms: int | None
    rent: int  # a month
    student: bool  # a house for students, where the rent is for each person
    when: str  # words that belong to the rent
    link: str


# A letting agent. "towns" are the ones where it has homes, and none means the whole country. "address" is the address of its
# list. "form" is how one home looks in the lines of such a page, where each link stands on a line of its own, like <https://...>.
class Agent(NamedTuple):
    site: str
    towns: list[str]
    address: str
    form: re.Pattern


# Agents whose own terms do not forbid automated reading. Checked on 2026-12-31: read a site's terms before adding it.
# Homes that are already let are left out by the forms, because only the words of a free home are in them.
AGENTS = [
    Agent("hunters.com", [], "https://www.hunters.com/search-results/for-letting/in-{town}/page-{page}/", re.compile(
        r"<(?P<link>[^>]+/properties-for-letting/[^>]+)>\nTo Let\n£(?P<rent>[\d,]+) PCM \| Available\n"
        r"(?:(?P<beds>\d+) bedrooms? )?(?P<what>[^\n]+?) To Let\n<[^>]+>\n(?P<name>[^\n]+)")),
    Agent("edward-carter.co.uk", ["Manchester", "Salford"],
          "https://www.edward-carter.co.uk/results?querytype=8&statustype=1&market=1&displayperpage=100", re.compile(
        r"<(?P<link>[^>]+/property/[^>]+)>\n(?P<name>[^\n<]+)\n(?:To Rent|New Instruction) - £(?P<rent>[\d,]+) pcm\n"
        r"(?:<[^>]+>\n)?Tenancy Info\n(?P<what>[^\n]+)\n(?P<beds>\d)\b")),
    Agent("curranshomes.co.uk", ["Chester", "Wrexham"], "https://curranshomes.co.uk/properties-to-let/page/{page}/", re.compile(
        r"\nTo Let\n<(?P<link>[^>]+/property/[^>]+)>\n(?P<name>[^\n]+)\nName/Number:[^\n]*\nStreet: ?(?P<unit>[^\n]*)\n[^£<]*?"
        r"Postcode: ?(?P<code>[^\n]*)\n(?:(?P<beds>\d+)\nBedrooms?\n)?[^£<]*£(?P<rent>[\d,]+) pcm")),
    Agent("linleyandsimpson.co.uk", ["Leeds", "Sheffield", "York", "Bradford", "Wakefield", "Harrogate", "Hull"],
          "https://www.linleyandsimpson.co.uk/property/to-rent/in-{town}/{size}{budget}page-{page}/", re.compile(
        r"<(?P<link>[^>]+/property-to-rent/(?:(?P<beds>\d+)-bedroom-)?(?P<what>[a-z-]+?)-to-rent-in-[^>]+)>\n(?:Student\n)?"
        r"(?P<name>[^<£]+?, [A-Z]{1,2}\d{1,2}[A-Z]?)\n[^<£]*£(?P<rent>[\d,]+) (?:pcm|(?P<each>per person per week))")),
    Agent("chartersestateagents.co.uk", ["Southampton", "Winchester", "Portsmouth", "Brighton"],
          "https://www.chartersestateagents.co.uk/property/to-rent/in-{town}/{size}{budget}page-{page}/", re.compile(
        r"£(?P<rent>[\d,]+) pcm\n<(?P<link>[^>]+/property-to-rent/(?:(?P<beds>\d+)-bedroom-)?(?P<what>[a-z-]+?)-to-rent-in-[^>]+)>\n"
        r"(?P<name>[^\n<]+)")),
    Agent("andrewsonline.co.uk", ["Bristol", "Bath", "Oxford", "Cheltenham", "Gloucester", "London"],
          "https://www.andrewsonline.co.uk/property-to-rent/properties-to-rent-in-{town}/page-{page}", re.compile(
        r"(?<!let agreed\n)<(?P<link>[^>]+/properties-to-rent/[^>]+)>\n(?:[^\n<]*\n)*?(?P<name>[^\n<]+)\n£(?P<rent>[\d,]+) per month\n"
        r"(?:(?P<beds>\d+) bedroom )?(?P<what>[^\n]+) to rent")),
    Agent("cityresidential.co.uk", ["Liverpool"],
          "https://cityresidential.co.uk/search/page/{page}/?address_keyword&department=residential-lettings", re.compile(
        r"<(?P<link>[^>]+/property/[^>]+)>\nTo Let\n(?P<name>[^\n<]+)\n(?:(?P<beds>\d+) Bed )?(?P<what>[^\n]+) To Let\n£(?P<rent>[\d,]+) pcm")),
    Agent("hern-crabtree.co.uk", ["Cardiff"], "https://www.hern-crabtree.co.uk/property-to-rent", re.compile(
        r"<(?P<link>[^>]+/property/[^>]+)>\n(?:To Rent|New Instruction)\sFind out more\n(?P<name>[^\n<]+)\n(?P<lowest>From )?£(?P<rent>[\d,]+) pcm\n"
        r"(?:<[^>]+>\n)?Tenancy Info\n(?P<beds>\d+) Bedrooms?")),
]

# The words for each type of home, in the order to look for them: a "studio flat" is a studio, and an advert for a flat can
# praise the house next door.
KINDS = {"room": r"^room\b|\b(house ?share|shared ?(house|flat|accommodation))\b", "studio": r"\bstudio\b",
         "flat": r"\b(flat|apartment|maisonette|penthouse|duplex)\b", "house": r"\b(house|bungalow|cottage|terraced?|detached|villa|mews|barn)\b"}
# The type can also stand in the address, like "Room 1, 25 Mill Road" or "Apartment 17".
UNIT = {"room": r"\broom \d", "studio": r"\bstudio \d", "flat": r"\b(flat|apartment) \w{0,3}\d\w{0,3}\b|\b(flats|apartments)\b"}
NOT_A_HOME = re.compile(r"\b(commercial|parking|garage|office|shop|retail|storage|land|industrial)\b", re.IGNORECASE)
# How many homes a list has, in the words of the different sites, and any rent on a page, also one of a home that is let.
TOTAL = re.compile(r"of (\d+) (?:results|properties)|(\d+) properties to rent|to rent in [^\n(]+\((\d+)\)", re.IGNORECASE)
RENT = re.compile(r"£[\d,]+ (?:pcm|per month|per person|\|)", re.IGNORECASE)
# The full postcode of a home in the data that some sites publish for other programs (schema.org).
PUBLISHED = re.compile(r'"url":"([^"]+)","address":\{[^}]*"postalCode":"([^"]+)"')


# Parts of a page that do not start a new line, and parts that nobody sees.
SAME_LINE = {"a", "b", "em", "i", "img", "small", "span", "strong", "sup", "u"}
HIDDEN = {"noscript", "script", "select", "style", "svg", "template"}


# Turns a web page into lines: every block starts a new one, and a link is a line of its own before its words.
class _Lines(HTMLParser):
    def __init__(self, address: str) -> None:
        super().__init__()
        self.address, self.parts, self.hidden = address, [], 0

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        self.hidden += tag in HIDDEN
        link = dict(attrs).get("href") if tag == "a" else None
        self.parts.append(f"\n<{urljoin(self.address, link)}>\n" if link else " " if tag in SAME_LINE else "\n")

    def handle_endtag(self, tag: str) -> None:
        self.hidden = max(0, self.hidden - (tag in HIDDEN))
        self.parts.append(" " if tag in SAME_LINE - {"a"} else "\n")

    def handle_data(self, text: str) -> None:
        if not self.hidden:
            self.parts.append(re.sub(r"\s+", " ", text))


def _lines(page: str, address: str) -> str:
    reader = _Lines(address)
    reader.feed(page)
    reader.close()
    text = re.sub(r" +", " ", "".join(reader.parts)).replace("£ ", "£").replace("’", "'")
    return re.sub(r"\s*\n\s*", "\n", text)


def _kind(words: dict[str, str], text: str) -> str:
    return next((kind for kind, pattern in words.items() if re.search(pattern, text, re.IGNORECASE)), "")


# One home from the parts of a form. None if it is no home, or if its link leads to another site.
def _home(agent: Agent, found: dict[str, str], published: dict[str, str]) -> LetHome | None:
    address, link = found["name"].replace("\n", ", "), found["link"]
    what = found.get("what", "").replace("-", " ")
    kind, unit = _kind(KINDS, what), _kind(UNIT, f"{address}, {found.get('unit', '')}")
    # "Room 1, 28 Mill Road" is a room, also when the site calls it a house.
    kind = unit if unit == "room" else kind or unit
    bedrooms = int(found["beds"]) if found["beds"] else None
    if site_of(link) != agent.site or (not kind and (NOT_A_HOME.search(what) or bedrooms is None)):
        return None
    if kind == "studio" or bedrooms == 0:
        kind, bedrooms = "studio", 0
    codes = find_postcodes(f"{found.get('code', '')} {published.get(link, '')} {address}")
    # Without a full postcode, the first half stands in the link, or at the end of the address.
    half = re.search(r"-([A-Z]{1,2}\d{1,2}[A-Z]?)/[^/]", link.upper()) or re.search(r"\b([A-Z]{1,2}\d{1,2}[A-Z]?)$", address)
    each, rent = bool(found.get("each")), int(found["rent"].replace(",", ""))
    return LetHome(agent.site, address[:80], codes[0] if codes else half[1] if half else "", kind, 1 if kind == "room" else bedrooms,
                   monthly(rent) if each else rent, each, "for each person" if each else "is the lowest rent there" if found.get("lowest") else "", link)


# The homes on one page of a list, and how many pages the whole list has.
def read_list(agent: Agent, page: str) -> tuple[list[LetHome], int]:
    text, published = _lines(page, agent.address), dict(PUBLISHED.findall(page))
    homes = [home for one in agent.form.finditer(text) if (home := _home(agent, one.groupdict(""), published))]
    rents = len(RENT.findall(text))
    # A site can change its pages at any time. On the screen that would look like a town without homes.
    if rents and not homes:
        logger.warning("%s shows %d rents but I could read no home: all are taken, or its pages have a new form", agent.site, rents)
    total = next((int(number) for number in sum(TOTAL.findall(text), ()) if number), 0)
    return homes, max(1, ceil(total / rents)) if rents else 1


# All homes of one agent in a town, or None if its site did not answer.
def _homes_of(agent: Agent, town: str, budget: float | None, bedrooms: float) -> list[LetHome] | None:
    def read(number: int) -> tuple[Iterable[LetHome], int]:
        url = agent.address.format(town=re.sub(r"[^a-z]+", "-", town.lower().replace("'", "")).strip("-"), page=number,
                                   size=f"{ceil(bedrooms)}-and-more-bedrooms/" if bedrooms >= 2 else "",
                                   budget=f"below-{ceil(budget)}/" if budget else "")

        def fetch() -> tuple[list[LetHome], int]:
            limits.take("pages", 1)
            return read_list(agent, get_page(url))

        homes, pages = get_or_fetch("list2:" + url, CACHE_TTL_SECONDS, fetch)
        return (LetHome(*home) for home in homes), pages

    # The first page is needed, because it says how many there are. A later one that fails only costs the homes on it.
    def later(number: int) -> Iterable[LetHome]:
        try:
            return read(number)[0]
        except limits.LimitReached:
            raise
        except RuntimeError as error:
            logger.warning("page %d of %s is missing: %s", number, agent.site, error)
            return []

    try:
        first, pages = read(1)
    # This is no fault of the site, so the visitor must read the real reason.
    except limits.LimitReached:
        raise
    except RuntimeError as error:
        logger.warning("%s is missing: %s", agent.site, error)
        return None
    # Many sites begin with their dearest homes. So of a long list we open pages from its whole length: the middle one of each part.
    numbers = sorted({ceil((part + 0.5) * pages / MOST_PAGES) for part in range(MOST_PAGES)})
    with ContextThreadPoolExecutor(AT_ONCE) as pool:
        # A list can move on while we read it, so a home can stand on two pages.
        return list({home.link: home for homes in pool.map(lambda number: first if number == 1 else later(number), numbers) for home in homes}.values())


# The regular homes to rent in a town, from every agent that works there, the sites we read, and those with a list that is missing.
# A few sites can also be asked for a budget and a size, so that the pages we open hold more homes that fit. "parts" are places in or
# next to this town. An agent for the whole country has lists for them too: the one for Leeds held none of the homes in Pudsey.
# Raises RuntimeError if no site answers.
def let_homes(town: str, budget: float | None = None, bedrooms: float = 0, parts: Iterable[str] = ()) -> tuple[list[LetHome], list[str], list[str]]:
    asked = [(agent, part) for part in parts for agent in AGENTS if not agent.towns]
    for agent in AGENTS:
        # An official name can be longer, like "Kingston upon Hull", and a site only knows its own name for a town.
        name = next((one for one in agent.towns if telling(one) <= telling(town)), "") if agent.towns else town
        asked += [(agent, name)] if name else []
    with ContextThreadPoolExecutor(len(asked)) as pool:
        found = list(pool.map(lambda one: _homes_of(*one, budget, bedrooms), asked))
    read, silent = ({agent.site for (agent, _), homes in zip(asked, found, strict=True) if (homes is None) is missing} for missing in (False, True))
    if not read:
        raise RuntimeError("The websites of the letting agents did not answer. Try again.")
    # A home can stand in the list of the town and in that of a part.
    return list({home.link: home for homes in found if homes for home in homes}.values()), sorted(read), sorted(silent)
