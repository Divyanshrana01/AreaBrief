# Tests for reading the lists of letting agents. The homes are made up, but each page has the same form as on the real site.
import contextvars
import json
import re
from collections import defaultdict
from statistics import mean

import pytest

from areabrief import lettings, limits
from areabrief.lettings import AGENTS, MOST_PAGES, LetHome, let_homes, read_list

HUNTERS = """<h1>Showing 2 of 2 results</h1>
<div><a href="https://www.hunters.com/properties-for-letting/2-bedrooms-flat-in-quay-9-mill-lane-salford-m5/1/"><img src="a.jpg"><div><span> To Let </span></div></a>
<div><div> £1,200 PCM | Available </div><div> 2 bedroom <span>Flat</span> <span> To Let </span></div>
<div><a href="https://www.hunters.com/properties-for-letting/2-bedrooms-flat-in-quay-9-mill-lane-salford-m5/1/"><span>Quay 9, Mill Lane, Salford</span></a></div></div></div>
<div><a href="https://www.hunters.com/properties-for-letting/1-bedroom-house-in-oak-road-salford-m7-2ab-m7/2/"><img src="b.jpg"><div><span> To Let </span></div></a>
<div><div> £650 PCM | Available </div><div> 1 bedroom <span>House</span> <span> To Let </span></div>
<div><a href="https://www.hunters.com/properties-for-letting/1-bedroom-house-in-oak-road-salford-m7-2ab-m7/2/"><span>Oak Road, Salford, M7 2AB</span></a></div></div></div>"""

# This site also publishes the full postcode of each home for other programs to read.
CARTER = """<script type="application/ld+json">[{"@type":"House","url":"https://www.edward-carter.co.uk/property/mill-lane-salford-m3/e-1/1","address":\
{"@type":"PostalAddress","streetAddress":"Mill Lane","postalCode":"M3 7AA"},"numberOfBedrooms":"0"}]</script>
<div><a href="https://www.edward-carter.co.uk/property/mill-lane-salford-m3/e-1/1"><img src="a.jpg"></a><h2>Mill Lane, Salford, M3</h2>
<h3><span>To Rent</span> - £925 pcm <a href="/cms/fees.pdf">Tenancy Info</a></h3><p>Fully furnished studio apartment, one minute from the best house party in town.</p>
<ul><li>0</li><li>1</li><li>1</li></ul></div>
<div><a href="https://www.edward-carter.co.uk/property/oak-road-manchester-m4/e-2/1"><img src="b.jpg"></a><h2>Oak Road, Manchester, M4</h2>
<h3><span>To Rent</span> - £1,300 pcm <a href="/cms/fees.pdf">Tenancy Info</a></h3><p>Two double bedroom house with a large living room.</p>
<ul><li>2</li><li>1</li><li>1</li></ul></div>"""

CURRANS = """<p>Showing 1–2 of 2 properties</p>
<li><div><a href="https://curranshomes.co.uk/property/oak-road-upton-ch2/?from=property-grid"><div>To Let</div><img src="a.jpg"></a></div>
<h4><a href="https://curranshomes.co.uk/property/oak-road-upton-ch2/">Oak Road, Upton, CH2</a></h4>
<ul><li>Name/Number: 16</li><li>Street: Oak Road</li><li>Town/City: Chester</li><li>County:</li><li>Postcode: CH2 1AB</li></ul>
<div><div><div>3</div><div>Bedrooms</div></div><div><div>1</div><div>Bathroom</div></div></div><div>&pound;1,350 pcm <span></span></div></li>
<li><div><a href="https://curranshomes.co.uk/property/mill-park-ch3/?from=property-grid"><div>To Let</div><img src="b.jpg"></a></div>
<h4><a href="https://curranshomes.co.uk/property/mill-park-ch3/">Mill Park, CH3</a></h4>
<ul><li>Name/Number:</li><li>Street: Apartment 17</li><li>Town/City: Chester</li><li>County:</li><li>Postcode: CH3 5AB</li></ul>
<div><div><div>2</div><div>Bedrooms</div></div></div><div>&pound;1,700 pcm <span></span></div></li>"""

LINLEY = """<h1>2 Properties to rent in Leeds below £900</h1>
<div><a href="/property-to-rent/6-bedroom-semi-detached-house-to-rent-in-oak-grove-leeds-hyde-park-ls6/loh1/"><img src="a.jpg"></a><span>Student</span>
<h2>Oak Grove<br>Leeds, Hyde Park, West Yorkshire, LS6</h2><p>Semi Detached House</p><ul><li>6</li><li>3</li></ul><p>£137 per person per week</p><p>6 Bedrooms</p></div>
<div><a href="/property-to-rent/2-bedroom-apartment-to-rent-in-mill-mount-leeds-west-yorkshire-ls16/lhr2/"><img src="b.jpg"></a>
<h2>Mill Mount, Leeds, West Yorkshire, LS16</h2><p>Apartment</p><ul><li>2</li><li>1</li></ul><p>£900 pcm</p><p>2 Bedrooms</p></div>"""

CHARTERS = """<h1>2 Properties to Rent in Southampton below £1,200</h1>
<div><a href="/property-to-rent/1-bedroom-sharedaccommodation-to-rent-in-mill-road-southampton-so17/sol1/"><img src="a.jpg"></a>
<a href="/property-to-rent/1-bedroom-sharedaccommodation-to-rent-in-mill-road-southampton-so17/sol1/"></a><p>£600 pcm</p>
<h2><a href="/property-to-rent/1-bedroom-sharedaccommodation-to-rent-in-mill-road-southampton-so17/sol1/">Mill Road, Southampton, SO17</a></h2><p>Shared accommodation</p></div>
<div><a href="/property-to-rent/2-bedroom-terraced-house-to-rent-in-oak-lane-hamble-so31/sol2/"><img src="b.jpg"></a>
<a href="/property-to-rent/2-bedroom-terraced-house-to-rent-in-oak-lane-hamble-so31/sol2/"></a><p>£1,150 pcm</p>
<h2><a href="/property-to-rent/2-bedroom-terraced-house-to-rent-in-oak-lane-hamble-so31/sol2/">Oak Lane, Hamble, SO31</a></h2><p>Terraced House</p></div>"""

ANDREWS = """<h1>Property to rent in Bristol <span>(3)</span></h1>
<div><div><a href="/properties-to-rent/end-of-terrace-house-to-rent-in-oak-road-bristol-bs10/1"><figcaption>A five-bedroom home, deposit £500.</figcaption>
<h4>Oak Road, Southmead, Bristol, BS10</h4><div><strong><span>&pound;2,800</span> <span> per month</span></strong></div><span>5 bedroom End of Terrace House to rent</span></a></div></div>
<div><div><span>let agreed</span><a href="/properties-to-rent/terraced-house-to-rent-in-gone-lane-bristol-bs3/2"><figcaption>Already taken.</figcaption>
<h4>Gone Lane, Bristol, BS3</h4><div><strong><span>&pound;2,150</span> <span> per month</span></strong></div><span>4 bedroom Terraced House to rent</span></a></div></div>
<div><div><a href="/properties-to-rent/flatapartment-to-rent-in-mill-back-bristol-bs1/3"><figcaption>City flat.</figcaption>
<h4>Mill Back, Bristol, BS1</h4><div><strong><span>&pound;1,250</span> <span> per month</span></strong></div><span>1 bedroom Flat/Apartment to rent</span></a></div></div>"""

CITY = """<h2>2 Properties to Rent</h2>
<div><a href="https://cityresidential.co.uk/property/mill-street-liverpool/"><div><span>To Let</span><img src="a.jpg"></div><h4>Mill Street, Liverpool, L6</h4>
<p>2 Bed Flat / Apartment To Let</p><h5> &pound;1,350 pcm </h5><div><p>AVAILABLE NOW!</p></div><ul><li><span>2</span></li></ul><button>MORE DETAILS</button></a></div>
<div><a href="https://cityresidential.co.uk/property/one-gone-west/"><div><span>Let Agreed</span><img src="b.jpg"></div><h4>One Gone West, L1</h4>
<p>2 Bed Flat / Apartment Let Agreed</p><h5> &pound;1,100 pcm </h5><div><p>Taken.</p></div><ul><li><span>2</span></li></ul><button>MORE DETAILS</button></a></div>"""

HERN = """<h2>Property to Rent</h2>
<div><a href="https://www.hern-crabtree.co.uk/property/mill-street-cathays-cf24/h-1/1"><span>To Rent</span><span>Find out more</span></a><h3>Mill Street, Cathays, Cardiff, CF24</h3>
<h4>£1,695 pcm <a href="/">Tenancy Info</a></h4><p>3 Bedrooms | 1 Bathroom | 1 Reception</p></div>
<div><a href="https://www.hern-crabtree.co.uk/property/y-plas-cardiff-cf10/h-2/1"><span>New Instruction</span><span>Find out more</span></a><h3>Y Plas, Cardiff, CF10</h3>
<h4>From £1,305 pcm <a href="/">Tenancy Info</a></h4><p>1 Bedroom | N Bathroom | 0 Reception</p></div>
<div><a href="https://www.hern-crabtree.co.uk/property/gone-road-cf11/h-3/1"><span>Let</span><span>Find out more</span></a><h3>Gone Road, Pontcanna, CF11</h3>
<h4>£1,800 pcm <a href="/">Tenancy Info</a></h4><p>3 Bedrooms | 2 Bathrooms | 1 Reception</p></div>"""

PAGES = {"hunters.com": HUNTERS, "edward-carter.co.uk": CARTER, "curranshomes.co.uk": CURRANS, "linleyandsimpson.co.uk": LINLEY,
         "chartersestateagents.co.uk": CHARTERS, "andrewsonline.co.uk": ANDREWS, "cityresidential.co.uk": CITY, "hern-crabtree.co.uk": HERN}


def agent(site):
    return next(one for one in AGENTS if one.site == site)


def homes_on(agent, page):
    return read_list(agent, page)[0]


# What code reads from a page, in short: the address, the postcode or its first half, the type, the bedrooms and the rent.
def in_brief(site, page):
    return [(home.building, home.postcode, home.kind, home.bedrooms, home.rent) for home in homes_on(agent(site), page)]


# Every agent on our list has a page here, so nobody can add one without a test.
def test_every_agent_has_a_test():
    assert {one.site for one in AGENTS} == set(PAGES)


@pytest.mark.parametrize("site, homes", [
    ("hunters.com", [("Quay 9, Mill Lane, Salford", "M5", "flat", 2, 1200), ("Oak Road, Salford, M7 2AB", "M7 2AB", "house", 1, 650)]),
    # The first has its postcode in the data for programs. The words of an advert can name more than one type.
    ("edward-carter.co.uk", [("Mill Lane, Salford, M3", "M3 7AA", "studio", 0, 925), ("Oak Road, Manchester, M4", "M4", "house", 2, 1300)]),
    # This list does not say what kind of home it is, but "Apartment 17" does.
    ("curranshomes.co.uk", [("Oak Road, Upton, CH2", "CH2 1AB", "", 3, 1350), ("Mill Park, CH3", "CH3 5AB", "flat", 2, 1700)]),
    ("linleyandsimpson.co.uk", [("Oak Grove, Leeds, Hyde Park, West Yorkshire, LS6", "LS6", "house", 6, 594),
                                ("Mill Mount, Leeds, West Yorkshire, LS16", "LS16", "flat", 2, 900)]),
    ("chartersestateagents.co.uk", [("Mill Road, Southampton, SO17", "SO17", "room", 1, 600), ("Oak Lane, Hamble, SO31", "SO31", "house", 2, 1150)]),
    ("andrewsonline.co.uk", [("Oak Road, Southmead, Bristol, BS10", "BS10", "house", 5, 2800), ("Mill Back, Bristol, BS1", "BS1", "flat", 1, 1250)]),
    ("cityresidential.co.uk", [("Mill Street, Liverpool, L6", "L6", "flat", 2, 1350)]),
    ("hern-crabtree.co.uk", [("Mill Street, Cathays, Cardiff, CF24", "CF24", "", 3, 1695), ("Y Plas, Cardiff, CF10", "CF10", "", 1, 1305)]),
])
def test_the_list_of_each_agent(site, homes):
    assert in_brief(site, PAGES[site]) == homes


# Each home links to its own page on the site of the agent, also when the page writes the short form of a link.
def test_the_links():
    assert [home.link for home in homes_on(agent("andrewsonline.co.uk"), ANDREWS)] == [
        "https://www.andrewsonline.co.uk/properties-to-rent/end-of-terrace-house-to-rent-in-oak-road-bristol-bs10/1",
        "https://www.andrewsonline.co.uk/properties-to-rent/flatapartment-to-rent-in-mill-back-bristol-bs1/3"]
    stranger = HUNTERS.replace("https://www.hunters.com/", "https://evil.example/")
    assert homes_on(agent("hunters.com"), stranger) == []


# What the words next to a rent mean: a rent for each person is student housing, and "from" is the lowest of several rents.
def test_the_words_next_to_a_rent():
    student, regular = homes_on(agent("linleyandsimpson.co.uk"), LINLEY)
    assert (student.student, regular.student) == (True, False) and student.when == "for each person"
    assert [home.when for home in homes_on(agent("hern-crabtree.co.uk"), HERN)] == ["", "is the lowest rent there"]


# "£99" for a flat with five bedrooms was a real one: surely a week and for each person, but the page does not say so. We never guess a rent.
# Shops stand in the same list as homes, and a "Property" with no type and no bedrooms for £75 was a parking space.
@pytest.mark.parametrize("old, new, left", [
    ("£1,200 PCM |", "£99 |", 1), ("£1,200 PCM |", "£250 PW |", 1), ("<span>Flat</span>", "<span>Commercial Property</span>", 1),
    ("2 bedroom <span>Flat</span>", "<span>Property</span>", 1), ("<span>Flat</span>", "<span>Property</span>", 2), ("| Available", "| Let Agreed", 0),
])
def test_what_is_not_a_home_with_a_clear_rent(old, new, left):
    assert len(homes_on(agent("hunters.com"), HUNTERS.replace(old, new))) == left


# "0 Bedroom" is a studio. It is not the same as a list that says nothing about bedrooms.
def test_zero_bedrooms_is_a_studio():
    assert in_brief("hern-crabtree.co.uk", HERN.replace("1 Bedroom |", "0 Bedroom |"))[1] == ("Y Plas, Cardiff, CF10", "CF10", "studio", 0, 1305)


# When the type is missing, the address can still say it.
def test_a_type_in_the_address():
    page = LINLEY.replace("2-bedroom-apartment-to-rent", "2-bedroom-property-to-rent")
    assert in_brief("linleyandsimpson.co.uk", page)[1][2] == ""
    for name, kind in {"Liv Apartments": "flat", "Flat 3": "flat", "Room 1": "room", "Apartment House Road": ""}.items():
        assert in_brief("linleyandsimpson.co.uk", page.replace("Mill Mount, Leeds", f"{name}, Mill Mount, Leeds"))[1][2] == kind, name


# A site called "Room 1, 28 Millfield Lane" a house with one bedroom. It is a room in that house, so there the address counts more.
def test_a_room_that_is_called_a_house():
    page = HUNTERS.replace("Oak Road, Salford, M7 2AB", "Room 1, Oak Road, Salford, M7 2AB").replace("1 bedroom <span>House", "5 bedroom <span>House")
    assert in_brief("hunters.com", page)[1] == ("Room 1, Oak Road, Salford, M7 2AB", "M7 2AB", "room", 1, 650)


# An address typed by hand can have a mistake: a real one said W6 for a home in NW6. The site writes the link itself.
def test_the_link_knows_the_postcode_better():
    page = HUNTERS.replace("Quay 9, Mill Lane, Salford", "Quay 9, Mill Lane, Salford, M6").replace("salford-m5/1/", "salford-m6-m5/1/")
    assert in_brief("hunters.com", page)[0][1] == "M5"


# Programs and hidden menus inside a page are not for visitors, so nothing in them counts.
def test_what_a_visitor_does_not_see():
    hidden = '<script>show("£5 PCM | Available")</script><style>.a{color:red}</style><noscript>Turn it on</noscript>'
    page = HUNTERS.replace("<div><div> £1,200", hidden + "<div><div> £1,200")
    assert page != HUNTERS and in_brief("hunters.com", page) == in_brief("hunters.com", HUNTERS)


# A home with an unknown number of bedrooms stays, and says so.
def test_unknown_bedrooms():
    assert in_brief("hunters.com", HUNTERS.replace("2 bedroom <span>Flat</span>", "<span>Flat</span>"))[0] == ("Quay 9, Mill Lane, Salford", "M5", "flat", None, 1200)


# The internet, with one page for each agent. "asked" holds the addresses that were opened.
@pytest.fixture
def web(monkeypatch):
    class Web:
        asked, down, pages = [], set(), dict(PAGES)

        def get(self, url):
            self.asked.append(url)
            site = next(site for site in self.pages if site in url)
            if site in self.down:
                raise RuntimeError(f"{site} is down")
            return self.pages[site]

    fake = Web()
    fake.asked = []
    monkeypatch.setattr(lettings, "get_page", fake.get)
    return fake


# An agent for one city is only asked about that city, and Hunters about every town.
@pytest.mark.parametrize("town, sites", [
    ("Salford", ["edward-carter.co.uk", "hunters.com"]), ("Chester", ["curranshomes.co.uk", "hunters.com"]), ("Norwich", ["hunters.com"]),
    # The official name of a city can be longer than the one on the list.
    ("Kingston upon Hull", ["hunters.com", "linleyandsimpson.co.uk"]), ("Brighton and Hove", ["chartersestateagents.co.uk", "hunters.com"]),
])
def test_who_is_asked(web, town, sites):
    homes, read, silent = let_homes(town)
    assert (read, silent) == (sites, []) and len(web.asked) == len(sites)
    assert {home.site for home in homes} == set(sites)


def test_the_address_of_a_list(web):
    let_homes("Newcastle upon Tyne", 900, 2)
    assert web.asked == ["https://www.hunters.com/search-results/for-letting/in-newcastle-upon-tyne/page-1/"]
    # Some lists can be asked for a budget and a size, so their few pages hold more homes that fit.
    web.asked.clear()
    let_homes("Leeds", 900.4, 2)
    assert "https://www.linleyandsimpson.co.uk/property/to-rent/in-leeds/2-and-more-bedrooms/below-901/page-1/" in web.asked
    web.asked.clear()
    let_homes("Kingston upon Hull", None, 1)
    assert "https://www.linleyandsimpson.co.uk/property/to-rent/in-hull/page-1/" in web.asked


# The list of a city does not hold the homes of the small towns around it. So the agent for the whole country is asked for them too.
def test_the_parts_of_a_town(web, monkeypatch):
    homes, read, silent = let_homes("Salford", None, 0, ["Eccles", "Swinton"])
    assert sorted(re.findall(r"in-([a-z-]+)/", " ".join(web.asked))) == ["eccles", "salford", "swinton"] and len(web.asked) == 4
    # All three lists of Hunters hold the same two homes here, and each home counts once.
    assert len(homes) == 4 and (read, silent) == (["edward-carter.co.uk", "hunters.com"], [])

    # One of these lists fails. What the others hold is shown, and the site is named, because homes are missing.
    def get(url):
        if "in-eccles" in url:
            raise RuntimeError("down")
        return web.get(url)

    monkeypatch.setattr(lettings, "get_page", get)
    homes, read, silent = let_homes("Salford", None, 0, ["Eccles"])
    assert len(homes) == 4 and (read, silent) == (["edward-carter.co.uk", "hunters.com"], ["hunters.com"])


# Nobody can use our website to flood theirs: each visitor may open only so many pages a day. The work runs in other threads,
# and there it must still count for the right visitor.
def test_only_so_many_pages_a_day(web, monkeypatch):
    monkeypatch.setattr(limits, "_here", defaultdict(float))
    monkeypatch.setitem(limits.A_DAY, "pages", 10)  # one visitor may use a fifth of it

    def ann(town):
        limits.VISITOR.set("ann")
        return let_homes(town)

    assert len(contextvars.copy_context().run(ann, "Salford")[0]) == 4 and len(web.asked) == 2
    with pytest.raises(limits.LimitReached, match="your part of today's pages of letting agents"):
        contextvars.copy_context().run(ann, "Norwich")
    assert len(web.asked) == 2
    # Also in the middle of a list: a list that ends early without a word would look like all there is.
    limits._here.clear()
    web.pages["hunters.com"] = HUNTERS.replace("2 of 2 results", "2 of 6 results")
    with pytest.raises(limits.LimitReached):
        contextvars.copy_context().run(ann, "Norwich")


# The first page says how many homes there are, so we open exactly as many pages as we need.
@pytest.mark.parametrize("total, pages", [(2, [1]), (3, [1, 2]), (5, [1, 2, 3]), (2 * MOST_PAGES, [1, 2, 3, 4, 5, 6]), (2 * MOST_PAGES + 1, [1, 2, 3, 5, 6, 7])])
def test_the_number_of_pages(web, total, pages):
    web.pages["hunters.com"] = HUNTERS.replace("2 of 2 results", f"2 of {total} results")
    homes = let_homes("Norwich")[0]
    assert sorted(web.asked) == [f"https://www.hunters.com/search-results/for-letting/in-norwich/page-{number}/" for number in pages]
    assert len(homes) == 2  # the same homes on every page count once


# Many sites begin with their dearest homes. Of a long list we open pages from its whole length, and never too many. Then cheap homes
# are found too, and the average is nearly right.
def test_a_long_list_is_read_evenly(web, monkeypatch):
    rents = [3000 - 25 * number for number in range(96)]  # 48 pages with two homes each, the dearest first

    def get(url):
        web.get(url)
        number = int(re.search(r"page-(\d+)", url)[1])
        dear, cheap = rents[2 * number - 2:2 * number]
        page = HUNTERS.replace("2 of 2 results", "2 of 96 results").replace("£1,200", f"£{dear:,}").replace("£650", f"£{cheap:,}")
        return page.replace("salford-m5/1/", f"salford-m5/{number}1/").replace("m7/2/", f"m7/{number}2/")

    monkeypatch.setattr(lettings, "get_page", get)
    read = [home.rent for home in let_homes("Norwich")[0]]
    assert len(web.asked) == MOST_PAGES + 1 and len(read) == 2 * MOST_PAGES
    assert abs(mean(read) - mean(rents)) < 50 and min(read) < 1000 and max(read) > 2500


# One site that is down must not hide the homes of the others. Only when no site answers there is nothing to show.
def test_one_site_is_down(web):
    web.down = {"edward-carter.co.uk"}
    homes, read, silent = let_homes("Salford")
    assert (read, silent) == (["hunters.com"], ["edward-carter.co.uk"]) and len(homes) == 2
    web.down = {"edward-carter.co.uk", "hunters.com"}
    with pytest.raises(RuntimeError, match="letting agents did not answer"):
        let_homes("Salford")


# A later page that fails only costs the homes on it.
def test_a_later_page_fails(web, monkeypatch):
    web.pages["hunters.com"] = HUNTERS.replace("2 of 2 results", "2 of 6 results")

    def get(url):
        if "page-2" in url:
            raise RuntimeError("down")
        return web.get(url)

    monkeypatch.setattr(lettings, "get_page", get)
    assert len(let_homes("Norwich")[0]) == 2


# When a site changes its form, code finds no homes. That must stand in the log, because on the screen it looks like an empty list.
def test_a_new_form_is_noticed(web, caplog):
    web.pages["hunters.com"] = HUNTERS.replace(" bedroom ", " bed ").replace("To Let", "For rent")
    assert let_homes("Norwich") == ([], ["hunters.com"], [])
    assert "hunters.com" in caplog.text and "form" in caplog.text
    caplog.clear()
    web.pages["hunters.com"] = "<p>Showing 0 of 0 results</p>"
    assert let_homes("Norwich") == ([], ["hunters.com"], []) and caplog.text == ""


# What was read is kept for a day, so a second search asks nobody.
def test_a_second_search_asks_nobody(web, monkeypatch):
    kept = {}

    def get_or_fetch(key, seconds, fetch):
        assert seconds == 24 * 60 * 60
        if key not in kept:
            kept[key] = json.dumps(fetch())
        return json.loads(kept[key])

    monkeypatch.setattr(lettings, "get_or_fetch", get_or_fetch)
    first = let_homes("Salford")
    asked = len(web.asked)
    assert let_homes("Salford") == first and len(web.asked) == asked
    assert all(isinstance(home, LetHome) for home in first[0])
