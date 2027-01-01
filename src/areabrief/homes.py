# Finds places to look for a home: links to other websites, found with Tavily, a web search service.
# No AI is used here. Code writes the search from the form, and code tidies what comes back.
# We show links only. We never copy adverts, and never show a price, because those are often out of date.
import json
import os
import re
from urllib.parse import urlsplit

import httpx
from pydantic import BaseModel

from areabrief import limits
from areabrief.cache import get_or_fetch
from areabrief.graph.baseline_b import POSTCODE
from areabrief.graph.plan import Slots, home_types, is_student
from areabrief.whereabouts import FILLER

SEARCH_URL = "https://api.tavily.com/search"
TIMEOUT_SECONDS = 15
# The same search within a day is answered from the cache, so it costs no credit.
CACHE_TTL_SECONDS = 24 * 60 * 60
# How many links to show in each list.
MOST_LINKS = 6

# Companies that run student housing. Add a site here to include it.
STUDENT_SITES = [
    "iqstudentaccommodation.com", "unitestudents.com", "truestudent.com", "sanctuary-students.com", "hellostudent.co.uk",
    "xeniastudents.com", "primestudentliving.com", "x1salesandlettings.com", "hoots.co.uk", "downingstudents.com",
    "mansionstudent.co.uk", "host-students.com",
]
# These sites do not allow automated tools, so we leave them out. PrimeLocation belongs to Zoopla.
# Vita Student does not allow links to its site without written consent, and Collegiate only allows links to its home page.
LEFT_OUT = ["rightmove.co.uk", "zoopla.co.uk", "primelocation.com", "onthemarket.com", "vitastudent.com", "collegiate-ac.com",
            "openrent.co.uk", "openrent.com"]

# An address with a long number or code is one advert. Those go out of date quickly, so we skip them.
ONE_ADVERT = re.compile(r"\d{5,}|/[0-9a-f]{8,}(/|$)")
# Blog posts, advice and guides have no homes, a link to page 19 of a list is a bad place to start, and a brochure can be years old.
NOT_A_START = re.compile(r"/(blog|advice|information|news|uploads)\b|\bguide\b|\.pdf\b|[?&]page=\d", re.IGNORECASE)
# Towns whose name starts with another town's name.
OTHER_TOWN = re.compile(r"\w+[\s-]le[\s-]\w+|newcastle[\s-]under[\s-]lyme", re.IGNORECASE)
# Words that a page with homes on it has in its name. Guides about a town do not.
FOR_SALE = re.compile(r"\bfor[ -]sale\b|\bto[ -]buy\b", re.IGNORECASE)
HAS_HOMES = re.compile(r"\b(to|for)[ -]rent\b|\bto[ -]let\b|\brooms\b|\baccommodation\b|\blettings\b", re.IGNORECASE)


# One link to show. "site" is the name of the website, like "hoots.co.uk".
class Link(BaseModel):
    title: str
    url: str
    site: str


# What the page gets back.
class PlacesToLook(BaseModel):
    where: str  # the town we searched for
    students: list[Link]
    areas: list[Link]


# The words to search for: the size and type of home, the town and the budget. Nothing else about the user is sent.
def home_search(slots: Slots) -> str:
    beds = next((rule.limit for rule in slots.rules if rule.about == "bedrooms" and rule.limit >= 1), None)
    buying = slots.deal == "buy"
    # With two types, like "a flat or a house", a search for either one would hide the other.
    kinds = home_types(slots)
    kind = kinds.pop() if len(kinds) == 1 else "homes"
    budget = next((rule.limit for rule in slots.rules
                   if rule.about == ("price" if buying else "rent") and rule.compare in ("at most", "under")), None)
    # Without "UK", a search for Lincoln finds only homes in Nebraska.
    return ((f"{beds:.0f} bedroom " if beds else "") + f"{kind} {'for sale' if buying else 'to rent'} in {slots.where}, UK"
            + (f" under £{budget:.0f}{'' if buying else ' a month'}" if budget else ""))


# Send one search to Tavily, or raise an error in plain words. A failed search is not tried again by itself.
def search(body: dict) -> list[dict]:
    key = os.environ.get("TAVILY_API_KEY")
    if not key:
        raise RuntimeError("The web search key is missing. Add TAVILY_API_KEY to the .env file.")

    def fetch() -> list[dict]:
        limits.take("searches", 1)
        try:
            reply = httpx.post(SEARCH_URL, headers={"Authorization": f"Bearer {key}"},
                               json=body | {"max_results": 20}, timeout=TIMEOUT_SECONDS)
            reply.raise_for_status()
            return reply.json()["results"]
        except httpx.HTTPStatusError as error:
            reason = {401: "The web search key was not accepted. Check TAVILY_API_KEY in the .env file.",
                      # 429 is too many searches at once. 432 and 433 mean the free searches are used up.
                      429: "The web search limit is reached.", 432: "The web search limit is reached.",
                      433: "The web search limit is reached."}
            raise RuntimeError(reason.get(error.response.status_code, "The web search did not answer. Try again.")) from None
        except (httpx.HTTPError, KeyError, ValueError):
            raise RuntimeError("The web search did not answer. Try again.") from None

    return get_or_fetch("places:" + json.dumps(body, sort_keys=True), CACHE_TTL_SECONDS, fetch)


# The name of the website in a link, without "www." and other short prefixes. Empty if it is not a normal web link.
def site_of(url: str) -> str:
    try:
        parts = urlsplit(url)
        return re.sub(r"^(www|m|en)\.", "", parts.hostname or "") if parts.scheme in ("http", "https") else ""
    except ValueError:
        return ""


# Cut a page title before its first price or its second part.
def short_title(title: str) -> str:
    text = re.split(r"\s*[|£]", title)[0]
    return re.sub(r"[\s,:-]*\b(from|under|up to)?[\s,:-]*$", "", text, flags=re.IGNORECASE)[:90]


# Turn search results into a short list of links: about the right town, and one for each website.
def tidy(pages: list[dict], where: str, students: bool, buying: bool = False) -> list[Link]:
    # The words that name the town. Short ones like "on" are skipped, but not "M5".
    town = [word for word in re.findall(r"\w+", where) if (len(word) > 2 and word.lower() not in FILLER) or re.search(r"\d", word)] or [where]
    names_town = re.compile(r"\b(" + "|".join(map(re.escape, town)) + r")\b", re.IGNORECASE)
    best: dict[str, tuple] = {}
    for page in pages:
        title, url, site = page["title"], page["url"], site_of(page["url"])
        name = f"{title} {url}"
        if not OTHER_TOWN.search(where):
            name = OTHER_TOWN.sub("", name)
        in_name = bool(names_town.search(name))
        # A student site we chose may name the town only in its text. Any other page must have it in its name.
        if not site or not (in_name or (students and names_town.search(page["content"]))):
            continue
        if any(site == bad or site.endswith("." + bad) for bad in LEFT_OUT) or ONE_ADVERT.search(urlsplit(url).path):
            continue
        if NOT_A_START.search(f"{title} {url}"):
            continue
        # A full postcode in the title or the address means one home. That is fine for a student building.
        if not students and (POSTCODE.search(f"{title} {url}".replace("-", " ").upper()) or not (FOR_SALE if buying else HAS_HOMES).search(name)):
            continue
        # The shortest address on a site is usually its page for the whole town.
        rank = (not in_name, len(url))
        if site not in best or rank < best[site][0]:
            best[site] = (rank, Link(title=short_title(title) or site, url=url, site=site))
    # Websites stay in the order Tavily first gave them, best match first.
    return [link for _, link in best.values()][:MOST_LINKS]


# Find links for the form. Raises RuntimeError with the reason if every search failed.
def places_to_look(slots: Slots) -> PlacesToLook:
    searches = {"areas": {"query": home_search(slots), "exclude_domains": LEFT_OUT, "country": "united kingdom"}}
    if is_student(slots) and slots.deal == "rent":  # nobody buys a room in a student building
        searches = {"students": {"query": f"student accommodation in {slots.where}", "include_domains": STUDENT_SITES}} | searches
    found, failed = {"students": [], "areas": []}, None
    for name, body in searches.items():
        try:
            found[name] = tidy(search(body), slots.where, name == "students", slots.deal == "buy")
        except RuntimeError as error:
            failed = error
    if failed and not any(found.values()):
        raise failed
    return PlacesToLook(where=slots.where, **found)
