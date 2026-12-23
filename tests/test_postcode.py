# json reads the saved reply, Path finds the fixtures folder.
import json
from pathlib import Path

# The tool we test, and the failure reply it should give.
from areabrief.schemas import ToolError
from areabrief.tools import postcode

# Folder that holds saved real replies from postcodes.io.
FIXTURES = Path(__file__).parent / "fixtures"


# Load the saved real reply for CH1 2HU, so tests never need the internet.
def load_saved_reply() -> dict:
    return json.loads((FIXTURES / "postcode_ch1_2hu.json").read_text())


# A real postcode: the tool should rename the API fields into our own fields.
def test_known_postcode(monkeypatch):
    saved = load_saved_reply()
    # Swap the web call for a fake that hands back the saved reply.
    monkeypatch.setattr(postcode, "get_json", lambda url: saved)

    result = postcode.lookup_postcode("CH1 2HU")

    assert result.easting == 340494
    assert result.northing == 366521
    assert result.local_authority == "Cheshire West and Chester"
    assert result.source == "postcodes.io"


# An unknown postcode: the web call fails, so the tool must return a ToolError.
def test_unknown_postcode(monkeypatch):
    # A fake web call that fails, like http.py does on a 404.
    def fake_get_json(url):
        raise RuntimeError("404 Not Found")

    monkeypatch.setattr(postcode, "get_json", fake_get_json)

    result = postcode.lookup_postcode("ZZ9 9ZZ")

    assert isinstance(result, ToolError)
    assert "404" in result.error


# A reply with a missing field: the tool must still return a ToolError, not crash.
def test_missing_field(monkeypatch):
    saved = load_saved_reply()
    # Remove one field to copy a broken or unusual reply.
    del saved["result"]["eastings"]
    monkeypatch.setattr(postcode, "get_json", lambda url: saved)

    result = postcode.lookup_postcode("CH1 2HU")

    assert isinstance(result, ToolError)
