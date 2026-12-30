# The rules for how our web pages look and behave, so a later change cannot break one without anyone noticing.
# These tests only read the files. They do not open a browser.
import re
from itertools import pairwise

import pytest
from fastapi.testclient import TestClient

from areabrief import adverts, api

client = TestClient(api.app)
PAGES = ("/", "/listings", "/tested")
STYLE = (api.WEB / "style.css").read_text() if (api.WEB / "style.css").exists() else ""
# Every file that says how something looks.
FILES = {path.name: path.read_text() for path in sorted(api.WEB.iterdir()) if path.suffix in (".html", ".css", ".js")}


# The value of one meta tag, by its name or property.
def meta(page: str, name: str) -> str:
    found = re.search(rf'<meta (?:name|property)="{name}" content="([^"]+)">', page)
    return found[1] if found else ""


# A shared link shows a title, a sentence and a picture. Other websites need the full address of the picture.
@pytest.mark.parametrize("address", PAGES)
def test_link_preview(address):
    page = client.get(address).text
    assert 50 <= len(meta(page, "description")) <= 160
    assert meta(page, "og:title") and meta(page, "og:description") == meta(page, "description")
    assert meta(page, "og:url") == "http://testserver" + address
    assert meta(page, "og:image") == "http://testserver/preview.jpg" and meta(page, "og:image:alt")
    assert meta(page, "twitter:card") == "summary_large_image"
    assert "{{" not in page


# Someone could send a made-up address for our site. It must not be able to add HTML to the page.
def test_address_is_made_safe():
    page = client.get("/", headers={"host": 'a"><script>alert(1)</script>'}).text
    assert "<script>alert(1)" not in page


# 1200 by 630 is the size that link previews use. Some apps skip a picture over 300 kB.
def test_preview_picture():
    reply = client.get("/preview.jpg")
    assert reply.status_code == 200 and reply.headers["content-type"] == "image/jpeg"
    # A JPEG file holds its height and width in this part.
    height, width = re.search(rb"\xff[\xc0\xc2]..\x08(..)(..)", reply.content, re.DOTALL).groups()
    assert (int.from_bytes(width), int.from_bytes(height)) == (1200, 630)
    assert len(reply.content) < 300_000


# The small picture in the browser tab. It shows on light and on dark tabs.
@pytest.mark.parametrize("address", PAGES)
def test_tab_icon(address):
    assert '<link rel="icon" href="/icon.svg" type="image/svg+xml">' in client.get(address).text
    reply = client.get("/icon.svg")
    assert reply.headers["content-type"].startswith("image/svg+xml") and "prefers-color-scheme: dark" in reply.text


# Every page uses the shared design system, and brings no colours or text sizes of its own.
@pytest.mark.parametrize("address", PAGES)
def test_design_system(address):
    assert client.get("/style.css").headers["content-type"].startswith("text/css")
    assert "javascript" in client.get("/shared.js").headers["content-type"]
    page = client.get(address).text
    assert '<link rel="stylesheet" href="/style.css">' in page and '<script src="/shared.js"></script>' in page
    # The tag for the browser's own bars holds a colour, so leave the meta tags out.
    looks = re.sub(r"<meta[^>]*>", "", page)
    assert not re.findall(r"#[0-9a-fA-F]{3,8}\b(?=[\"; ,)])|\b(?:rgba?|oklch)\(|hsl\(\d", looks)
    assert not re.findall(r"font-size: \d", looks)


# Each colour is written as hue, strength and lightness. Day and night shades of one colour share the same hue.
def test_shades_share_a_hue():
    day, night = (dict(re.findall(r"--([\w-]+): hsl\(var\(--(\w+)\)", block))
                  for block in re.findall(r":root(?:\[data-mode=night\])? \{(.*?)\n\}", STYLE, re.DOTALL)[:2])
    assert day == night and {"page", "paper", "wash", "line", "soft", "ink", "good", "bad", "part", "shadow"} <= set(day)
    # No colour in the map file or the design system can slip in without a named hue.
    for name in ("style.css", "map.js"):
        assert not re.findall(r"#[0-9a-fA-F]{3,8}\b(?=[\"; ,)])|hsl\(\d", FILES[name])


# A dark, light or grey shadow looks dirty on a coloured map, so every shadow uses the tinted one.
def test_shadows_are_tinted():
    for name, text in FILES.items():
        for shadow in re.findall(r"box-shadow: ([^;}]+)", text):
            assert shadow.startswith(("none", "0 0 0 ", "inset 0 0 0 ")) or "var(--shadow)" in shadow, (name, shadow)


# The height of a phone screen changes when the browser hides its bars. Only svh stays the same, so nothing jumps.
def test_pages_do_not_jump():
    assert "100svh" in FILES["index.html"] and "100svh" in FILES["listings.html"]
    for name, text in FILES.items():
        assert not re.findall(r"\d(?:vh|dvh|lvh)\b", text), name


# People who use a keyboard must always see where they are.
def test_focus_ring_stays():
    assert re.search(r":focus-visible \{ outline: 2px solid", STYLE)
    for name, text in FILES.items():
        assert not re.findall(r"outline(?:-width|-style)?: ?(?:0|none)", text), name
    # At the edge of the screen the ring needs some room. It must not hide behind a part that always stays in view either:
    # the names of the columns on the test page, and the message box in the chat.
    assert re.search(r":focus-visible \{[^}]*scroll-margin-block: \d", STYLE)
    assert "scroll-padding-top" in FILES["results.html"] and "scroll-padding-bottom" in FILES["listings.html"]


# steps() shows only a few pictures a second, which looks choppy.
def test_motion_is_smooth():
    for name, text in FILES.items():
        assert "steps(" not in text, name
    assert "< 24" in FILES["map.js"]
    # All shadows are one long path. closePath() goes over the whole path each time, which froze the page for 2 seconds.
    assert "closePath(" not in FILES["index.html"]


# The one gradient follows an ease curve: it changes slowly at both ends and fastest in the middle.
def test_gradients_are_eased():
    gradients = [found for text in FILES.values() for found in re.findall(r"gradient\((.*)\);", text)]
    assert len(gradients) == 1
    strength = [1.0, *(float(number) for number in re.findall(r"/ ([\d.]+)\)", gradients[0]))]
    changes = [before - after for before, after in pairwise(strength)]
    middle = len(changes) // 2
    assert strength[-1] == 0 and min(changes) > 0
    assert changes[: middle] == sorted(changes[: middle]) and changes[middle:] == sorted(changes[middle:], reverse=True)


# Boxes and highlights stick out past the words, so the words inside them start on the same line as all other words.
@pytest.mark.parametrize(("name", "box"), [
    ("style.css", "pre"), ("style.css", ".ask"), ("style.css", ".field"),
    ("index.html", ".onmap"), ("index.html", ".versus .chip:first-child"),
    ("listings.html", ".you"), ("listings.html", ".ideas .chip"), ("listings.html", ".stops"),
])
def test_boxes_stick_out(name, box):
    assert re.search(re.escape(box) + r"[^{}]*\{[^}]*margin(?:-left)?: (?:0 )?calc\(-1 \* var\(--out\)\)", FILES[name])


# Words on a button stay on one line. Small text is never thin, because its size and weight are set together.
def test_text_rules():
    assert re.search(r"button \{[^}]*white-space: nowrap", STYLE)
    assert re.search(r"--text-small: 500 ", STYLE) and re.search(r"--text-code: 500 ", STYLE)
    assert "slashed-zero" in STYLE
    # The marks of a quote hang outside its words.
    assert re.search(r"\.quote::before \{[^}]*right: 100%", STYLE)
    # Safari can hang marks by itself too. In a quote, the last mark would then cover the full stop. In code, the first
    # bracket would move out of line.
    for name in (r"\.quote", "pre"):
        assert re.search(rf"\n{name} \{{[^}}]*hanging-punctuation: none", STYLE), name


# Colour never carries a message alone. The map also uses another shape and other words for a fatal collision.
def test_words_not_only_colour():
    front = FILES["index.html"]
    assert "A triangle marks a fatal one" in front and "do not rely on it" in front
    assert "Does not fit" in FILES["listings.html"] and "Check before you pay" in FILES["listings.html"]


# Adverts are kept for a day, so "today" could be yesterday. The words on the page must fit the time we keep them.
def test_age_of_the_adverts():
    assert adverts.CACHE_TTL_SECONDS == 24 * 60 * 60
    assert "in the last 24 hours" in FILES["listings.html"] and "today" not in FILES["listings.html"]


# With a Chinese or Japanese keyboard, Enter also accepts the word someone is typing. That must not send the message.
# Safari does not say that a word is being typed. It only gives the key another number, 229.
def test_enter_can_belong_to_the_keyboard():
    senders = [line for text in FILES.values() for line in text.splitlines() if 'event.key === "Enter"' in line]
    assert len(senders) == 2
    assert all("!event.isComposing" in line and "event.keyCode !== 229" in line for line in senders)


# The map library makes every pin a button called "Map marker", which no key can reach. The label of the map says more,
# so screen readers skip the pins.
@pytest.mark.parametrize("name", ("index.html", "listings.html"))
def test_pins_are_not_fake_buttons(name):
    code = FILES[name]
    before = [code[max(0, found.start() - 700):found.start()] for found in re.finditer(r"new maplibregl\.Marker\(", code)]
    assert before and all('"aria-hidden", "true"' in text for text in before)


# The site opens with a picture of one place. It is cut out, so it fits on the page by day and by night.
@pytest.mark.parametrize("mode", ("day", "night"))
def test_opening_picture(mode):
    reply = client.get(f"/opening-{mode}.webp")
    assert reply.status_code == 200 and reply.headers["content-type"] == "image/webp"
    assert len(reply.content) < 300_000


# The owner asked for 2 to 3 seconds, and then a fade into the page.
def test_opening_is_short():
    shortest, longest = (int(re.search(rf"\b{name} = (\d+)", FILES["index.html"])[1]) for name in ("SHOW_MS", "MOST_MS"))
    assert 2000 <= shortest <= longest <= 3000


# The opening must not stand in the way. It stays away from people who ask for less movement or for a postcode, and from
# those who come back from another page of ours. If the rest of the page fails, it still goes away by itself.
def test_opening_lets_people_through():
    page = FILES["index.html"]
    start = page[page.index("<body>"):page.index('<div class="layout">')]
    assert all(reason in start for reason in ("prefers-reduced-motion: reduce", "postcode", "document.referrer", "back_forward", "reload"))
    assert 'aria-hidden="true"' in start and re.search(r"setTimeout\(.*\.remove\(\), \d{4}\)", start)
    assert 'cover.style.pointerEvents = "none"' in page


# Large letters must not change their typeface while someone looks at them. So they wait for it, but never for long.
def test_opening_waits_for_its_typeface():
    page = FILES["index.html"]
    assert re.search(r"\.opening p, \.scene \{[^}]*opacity: 0", page)
    [weight, family], [limit] = re.search(r'fonts\.load\("(\d+) 1em (\w+)"\)', page).groups(), re.search(r"race\(\[there, wait\((\d+)\)", page).groups()
    assert re.search(rf"--text-huge: {weight} ", FILES["style.css"]) and re.search(rf"--face: {family},", FILES["style.css"]) and int(limit) <= 1200


# The large headline of the opening glides to the normal one. That works only if both have the same words in the same rows.
def test_opening_headline():
    page = FILES["index.html"]
    [small], [large] = re.findall(r"<h1>(.+?)</h1>", page), re.findall(r"<p>(.+?)</p><div class=\"scene\">", page)
    assert small == large
    widths = [rule for rule in re.findall(r"([^{}]+)\{[^{}]*max-width: [\d.]+em", page) if "h1" in rule]
    assert widths and all(".opening p" in rule for rule in widths)
