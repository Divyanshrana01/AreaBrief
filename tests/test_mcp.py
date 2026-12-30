# Tests for the plug that lets other AI apps use our look-ups. The other app is the official MCP client.
import asyncio
import threading
import time
from types import SimpleNamespace

import httpx
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from mcp import Client, StdioServerParameters
from pydantic import BaseModel

from areabrief import api, mcp_server
from areabrief.schemas import ToolError

LOOK_UPS = {"lookup_postcode", "get_crime", "get_sale_prices", "get_collisions", "nearest_stations", "nearby_groceries",
            "nearest_stops", "get_average_rents"}


class Shops(BaseModel):
    count: int
    source: str = "a list of shops"


# A pretend look-up. Its errors are answers, like in our real ones.
def count_shops(postcode: str, radius_m: int = 1000) -> Shops | ToolError:
    """Count the shops near a postcode."""
    if postcode == "slow":
        time.sleep(1)
    if postcode == "broken":
        raise ValueError("password of the database")
    return Shops(count=radius_m // 100) if postcode != "ZZ1 1ZZ" else ToolError(error="No postcode ZZ1 1ZZ")


# Ask the server as an outside app does. "to" is the server itself, a web address or a program to start.
def ask(to, *calls, **settings):
    async def talk():
        async with Client(to, **settings) as app:
            return SimpleNamespace(version=app.protocol_version, says=app.instructions, tools=(await app.list_tools()).tools,
                                   answers=[await app.call_tool(name, asked) for name, asked in calls])
    return asyncio.run(talk())


# A server with only the pretend look-up.
@pytest.fixture
def small():
    server = mcp_server.MCPServer("small")
    mcp_server.plug_in(server, count_shops)
    return server


# An outside app sees all our look-ups: what they are for, what they need and what they give back. None of them changes anything.
def test_all_look_ups_are_there():
    found = ask(mcp_server.server)
    assert "lookup_postcode" in found.says
    assert {tool.name for tool in found.tools} == LOOK_UPS
    for tool in found.tools:
        assert tool.annotations.read_only_hint
        assert len(tool.description) > 40
        assert tool.input_schema["required"]
        assert "source" in tool.output_schema["properties"], tool.name  # each answer says where it comes from


def test_a_good_answer(small):
    [found] = ask(small, ("count_shops", {"postcode": "CH1 2HU", "radius_m": 500})).answers
    assert not found.is_error
    assert found.structured_content == {"count": 5, "source": "a list of shops"}


# Our look-ups return an error as an answer. The other AI must see that the call failed, or it takes the error for a fact.
def test_an_error_is_a_failed_call(small):
    unknown, wrong, broken = ask(small, ("count_shops", {"postcode": "ZZ1 1ZZ"}), ("count_shops", {"radius_m": "far"}),
                                 ("count_shops", {"postcode": "broken"})).answers
    assert unknown.is_error and "No postcode ZZ1 1ZZ" in unknown.content[0].text
    assert wrong.is_error
    # A crash tells nothing about the inside of our program.
    assert broken.is_error and "password" not in broken.content[0].text


# The website serves the same look-ups at /mcp, for the new version of MCP and for the older one, both without sessions.
@pytest.mark.parametrize("version, mode", [("2026-07-28", "auto"), ("2025-11-25", "legacy")])
def test_on_the_website(site, version, mode):
    found = ask(site + "/mcp", mode=mode)
    assert found.version == version
    assert {tool.name for tool in found.tools} == LOOK_UPS


# How an app with an older version of MCP says hello.
HELLO = {"json": {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {
    "protocolVersion": "2025-11-25", "capabilities": {}, "clientInfo": {"name": "test", "version": "1"}}},
    "headers": {"Accept": "application/json, text/event-stream"}}


# Nothing in the reply may ask the app to remember a session.
def test_no_sessions(site):
    reply = httpx.post(site + "/mcp", **HELLO)
    assert reply.status_code == 200
    assert "mcp-session-id" not in reply.headers


# Tests and some tools start the website more than once in the same program. The plug works each time.
def test_it_can_start_again():
    app = FastAPI(lifespan=api.at_start)
    for _ in range(2):
        with TestClient(app) as client:
            assert client.post("/mcp", **HELLO).status_code == 200


# Hosted under a real name it must work too. A web page of somebody else must not be able to use it from a visitor's browser.
@pytest.mark.parametrize("headers, status", [({"Host": "areabrief.example"}, 200), ({"Origin": "https://other.example"}, 403)])
def test_who_may_call(site, headers, status):
    assert httpx.post(site + "/mcp", json=HELLO["json"], headers=HELLO["headers"] | headers).status_code == status


# A slow look-up must not stop the website for everybody else.
def test_a_slow_look_up_does_not_block(site, monkeypatch):
    mcp_server.plug_in(mcp_server.server, count_shops)
    try:
        slow = threading.Thread(target=ask, args=(site + "/mcp", ("count_shops", {"postcode": "slow"})))
        slow.start()
        time.sleep(0.4)
        start = time.monotonic()
        assert httpx.get(site + "/examples").status_code == 200
        assert time.monotonic() - start < 0.3
        assert slow.is_alive()
        slow.join()
    finally:
        mcp_server.server.remove_tool("count_shops")


# The other pages and errors of the website stay as they were.
def test_the_website_stays_the_same(site):
    assert httpx.get(site + "/nothing-here").json() == {"detail": "Not Found"}
    assert httpx.get(site + "/chat").status_code == 405


# An app that starts programs on your own computer, like Claude Desktop, can run it without the website.
def test_as_a_program():
    found = ask(StdioServerParameters(command="uv", args=["run", "python", "-m", "areabrief.mcp_server"]))
    assert {tool.name for tool in found.tools} == LOOK_UPS
