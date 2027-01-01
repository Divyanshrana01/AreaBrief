# Tests for the limits that keep one visitor, or one busy day, from using up the money. Nothing here calls the real AI.
import contextvars
import json
import os
import time
import uuid
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import httpx
import openai
import pytest
import redis
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_openai import ChatOpenAI

from areabrief import adverts, api, limits, llm
from areabrief.tools.postcode import PostcodeResult

# Read before conftest.py turns Redis off for each test.
REDIS_URL = os.environ.get("REDIS_URL")
CHESTER = PostcodeResult(postcode="CH1 2HU", lat=53.19, lon=-2.89, easting=340500, northing=366500,
                         local_authority="Cheshire West and Chester")


# These tests are about what costs money, so only the AI and the web search get pretend answers.
@pytest.fixture(autouse=True)
def nothing_used(monkeypatch, others_know_nothing):
    monkeypatch.setattr(limits, "_here", defaultdict(float))


# Do some work for a visitor, the way the website does.
def as_visitor(name, work, *args):
    def run():
        limits.VISITOR.set(name)
        return work(*args)
    return contextvars.copy_context().run(run)


# What is counted so far, for one visitor or for all together.
def used(what, visitor=""):
    return sum(amount for name, amount in limits._here.items() if name.startswith(what) and name.endswith(visitor or name))


# One visitor stops at a fifth of the day. The next visitor can still go on.
def test_one_visitor_cannot_use_up_the_day(monkeypatch):
    monkeypatch.setitem(limits.A_DAY, "searches", 10)
    for _ in range(2):
        as_visitor("ann", limits.take, "searches", 1)
    with pytest.raises(limits.LimitReached, match="You have used your part of today's web searches"):
        as_visitor("ann", limits.take, "searches", 1)
    as_visitor("bob", limits.take, "searches", 1)


# 200 visitors at the same moment never get more than the day has. This is where "look first, then add" goes wrong.
@pytest.mark.parametrize("place", ["memory", "redis"])
def test_many_at_once_stay_inside_the_day(monkeypatch, place):
    what = f"test-{uuid.uuid4()}"  # a name of its own, so the real counts are never touched
    monkeypatch.setitem(limits.A_DAY, what, 0.5)
    monkeypatch.setitem(limits.NAMES, what, "tests")
    if place == "redis":
        if not REDIS_URL:
            pytest.skip("needs Redis: run with uv run --env-file .env pytest")
        monkeypatch.setenv("REDIS_URL", REDIS_URL)

    def one(number):
        try:
            as_visitor(f"visitor {number}", limits.take, what, 1 / 128)
            return 1
        except limits.LimitReached as error:
            assert "Today's tests are used up" in str(error)
            return 0

    try:
        with ThreadPoolExecutor(50) as pool:
            assert sum(pool.map(one, range(200))) == 64
        assert bool(limits._here) == (place == "memory")
    finally:
        if place == "redis":
            store = redis.Redis.from_url(REDIS_URL)
            names = list(store.scan_iter(f"*{what}*"))
            assert all(0 < store.ttl(name) <= 24 * 60 * 60 for name in names)  # visitors are forgotten after a day
            store.delete(*names)


# If Redis is down, the limits still hold. They are kept in memory then.
def test_redis_down_still_counts(monkeypatch):
    monkeypatch.setenv("REDIS_URL", "redis://localhost:1/0")  # nothing listens on port 1
    monkeypatch.setitem(limits.A_DAY, "searches", 5)
    as_visitor("ann", limits.take, "searches", 1)
    with pytest.raises(limits.LimitReached):
        as_visitor("ann", limits.take, "searches", 1)


# Test runs and scripts have no visitor. Nothing is counted for them and nothing stops them.
def test_only_the_website_counts():
    limits.take("dollars", 1_000_000)
    assert not limits._here


# Behind one IPv6 connection there are more addresses than anyone can count, so the first half says who it is.
@pytest.mark.parametrize("address, other, same", [
    ("81.2.69.160", "81.2.69.161", False),
    ("2001:db8:1:2:aaaa::1", "2001:db8:1:2:bbbb::9", True),
    ("2001:db8:1:2::1", "2001:db8:1:3::1", False),
    ("::ffff:81.2.69.160", "81.2.69.160", True),  # an old address in the new form
    ("::ffff:81.2.69.160", "::ffff:81.2.69.161", False),
    ("testclient", "testclient", True),
])
def test_visitor(address, other, same):
    assert (limits.visitor_of(address) == limits.visitor_of(other)) == same


# The tokens of one pretend answer. OpenAI still had half of the text it was sent, so that half was cheap.
USED = {"input_tokens": 1000, "output_tokens": 100, "total_tokens": 1100, "input_token_details": {"cache_read": 500}}


# An AI that answers with some text, and says what it used.
def fake_ai(monkeypatch, answer="{}", error=None):
    def reply(self, *args, **settings):
        if error:
            raise error
        message = AIMessage(answer, usage_metadata=USED)
        return ChatResult(generations=[ChatGeneration(message=message)])
    monkeypatch.setenv("OPENAI_API_KEY", "test")
    monkeypatch.setattr(ChatOpenAI, "_generate", reply)


ONE_CALL = llm.price_of(USED)


# After the call only its real price is counted, not the bigger amount that was set aside for it.
def test_the_real_price_is_counted(monkeypatch):
    fake_ai(monkeypatch)
    as_visitor("ann", llm.get_llm().invoke, "hello")
    assert used("dollars", "ann") == pytest.approx(ONE_CALL)


# When OpenAI is down nothing was paid, so an hour without it must not use up the day.
def test_a_failed_call_costs_nothing(monkeypatch):
    fake_ai(monkeypatch, error=openai.APIConnectionError(request=httpx.Request("POST", "https://api.openai.com")))
    with pytest.raises(openai.APIConnectionError):
        as_visitor("ann", llm.get_llm().invoke, "hello")
    assert used("dollars") == pytest.approx(0)


# When we stop waiting, OpenAI may still finish the answer and charge for it. So that money stays counted.
def test_a_call_we_gave_up_on_is_counted(monkeypatch):
    fake_ai(monkeypatch)
    monkeypatch.setattr(ChatOpenAI, "_generate", lambda *args, **settings: time.sleep(0.3))
    with pytest.raises(openai.APITimeoutError):
        as_visitor("ann", llm.get_llm(longest=0.01).invoke, "hello")
    assert used("dollars", "ann") > 0


# The web search service, with two pages about Chester on sites we may read.
def fake_search(monkeypatch):
    pages = [{"url": f"https://hoots.co.uk/chester-{number}", "title": "Rooms in Chester", "content": "Chester",
              "raw_content": f"Student rooms in Chester. Room {number} £500 per month."} for number in (1, 2)]
    monkeypatch.setenv("TAVILY_API_KEY", "test")
    monkeypatch.setattr("areabrief.homes.httpx.post", lambda *args, **settings: httpx.Response(
        200, json={"results": pages}, request=httpx.Request("POST", "https://api.tavily.com")))
    # No other outside service is asked.
    for module in (api, adverts):
        for name, answer in {"town_of": "Chester", "town_around": ("Chester", False), "centre_of": CHESTER, "spot_of": CHESTER, "for_map": None, "campuses": [], "fit_map": None}.items():
            if hasattr(module, name):
                monkeypatch.setattr(module, name, lambda *args, answer=answer, **settings: answer)


NEED = {"where": "Chester", "deal": "rent", "about_you": ["student"]}
CHECK = {"listings": [{"postcode": "CH1 2HU", "rent": 700, "per": "month", "bedrooms": 1, "price": None, "what": ""}],
         "rules": [{"text": "rent at most £800", "about": "rent", "measure": "", "compare": "at most", "limit": 800, "unit": "£ a month"}]}


# Every address that costs money counts for the visitor who asked, also the work that runs in other threads.
@pytest.mark.parametrize("address, body, calls, searches", [
    ("/chat", {"message": "I need a flat in Chester"}, 1, 0),
    ("/brief", {"question": "Is CH1 2HU quiet?"}, 1, 0),
    ("/check", CHECK, 1, 0),
    ("/homes", NEED, 2, 1),
    ("/rents", {"place": "Chester", "slots": NEED}, 2, 1),
    ("/places", NEED, 0, 2),
])
def test_every_paid_address_counts(monkeypatch, address, body, calls, searches):
    fake_ai(monkeypatch)
    fake_search(monkeypatch)
    TestClient(api.app, client=("81.2.69.160", 5000)).post(address, json=body)
    assert round(used("dollars", "81.2.69.160") / ONE_CALL) >= calls
    assert used("dollars", "81.2.69.160") == pytest.approx(used("dollars") / 2)  # once for the visitor, once for the day
    assert used("searches", "81.2.69.160") == searches


# A visitor who used up their part reads why, and not "try again".
@pytest.mark.parametrize("address, body, what", [
    ("/chat", {"message": "I need a flat in Chester"}, "dollars"),
    ("/brief", {"question": "Is CH1 2HU quiet?"}, "dollars"),
    ("/homes", NEED, "dollars"),
    ("/homes", NEED, "searches"),
    ("/rents", {"place": "Chester", "slots": NEED}, "dollars"),
    ("/places", NEED, "searches"),
])
def test_the_visitor_reads_why(monkeypatch, address, body, what):
    fake_ai(monkeypatch)
    fake_search(monkeypatch)
    monkeypatch.setitem(limits.A_DAY, what, 0)
    reply = TestClient(api.app).post(address, json=body)
    if address == "/brief":  # the answer has already started, so the reason comes as its last line
        assert json.loads(reply.text.splitlines()[-1])["message"].startswith("You have used your part of today's")
    else:
        assert reply.status_code == 429
        assert reply.json()["detail"].startswith("You have used your part of today's")


# Checking homes needs the AI only for the words. The table with the facts comes from code, so it comes anyway.
def test_check_still_answers_without_money(monkeypatch):
    fake_ai(monkeypatch)
    fake_search(monkeypatch)
    monkeypatch.setitem(limits.A_DAY, "dollars", 0)
    last = json.loads(TestClient(api.app).post("/check", json=CHECK).text.splitlines()[-1])
    assert last["event"] == "answer"
    assert last["places"][0]["facts"][0]["result"] == "fits"


# 60 slow requests at once. A visitor who only wants the front page must not wait for them.
def test_slow_requests_do_not_block_the_page(monkeypatch):
    monkeypatch.setattr(api, "get_llm", lambda **settings: None)
    monkeypatch.setattr(api, "chat", lambda *args: time.sleep(1) or SimpleNamespace(_asdict=dict, slots=api.Slots()))
    with TestClient(api.app) as client, ThreadPoolExecutor(60) as pool:
        slow = [pool.submit(client.post, "/chat", json={"message": "hello"}) for _ in range(60)]
        time.sleep(0.3)
        start = time.monotonic()
        assert client.get("/examples").status_code == 200
        assert time.monotonic() - start < 0.5
        assert all(one.result().status_code == 200 for one in slow)
