# pytest runs the tests. The cache is off in every test (see conftest.py).
import pytest

# The tool we test, and the failure reply it should give.
from areabrief.schemas import ToolError
from areabrief.tools import crime

# A small fake police API: three months on offer, newest first, like the real one.
FAKE_DATES = [{"date": "2026-10"}, {"date": "2026-09"}, {"date": "2026-08"}]
FAKE_CRIMES = {
    "2026-10": [{"category": "violent-crime"}, {"category": "shoplifting"}],
    "2026-09": [{"category": "violent-crime"}],
    "2026-08": [{"category": "burglary"}, {"category": "violent-crime"}],
}


# Swap the real web call for the fake API above. Records each address asked for.
@pytest.fixture
def fake_api(monkeypatch):
    asked = []

    def fake_get_json(url):
        asked.append(url)
        if url.endswith("/crimes-street-dates"):
            return FAKE_DATES
        month = url.rsplit("date=", 1)[1]
        return FAKE_CRIMES[month]

    monkeypatch.setattr(crime, "get_json", fake_get_json)
    return asked


# Normal case: all three months added up, biggest category first.
def test_counts_by_category(fake_api):
    result = crime.get_crime(53.192445, -2.892096, months=3)

    assert result.months == ["2026-08", "2026-09", "2026-10"]
    assert result.total == 5
    assert result.by_category == {"violent-crime": 3, "shoplifting": 1, "burglary": 1}
    # Dict equality ignores order, so check the biggest category comes first separately.
    assert next(iter(result.by_category)) == "violent-crime"


# Asking for 1 month uses only the newest month.
def test_newest_month_only(fake_api):
    result = crime.get_crime(53.192445, -2.892096, months=1)
    assert result.months == ["2026-10"]
    assert result.total == 2


# The web address uses the rounded coordinates and the right month.
def test_request_address(fake_api):
    crime.get_crime(53.1924451234, -2.892096, months=1)
    assert fake_api[-1].endswith("lat=53.192445&lng=-2.892096&date=2026-10")


# months of 0, a negative one, or one above the limit is refused before any web call.
@pytest.mark.parametrize("months", [0, -1, crime.MAX_MONTHS + 1])
def test_bad_months(months, fake_api):
    result = crime.get_crime(53.19, -2.89, months=months)
    assert isinstance(result, ToolError)
    assert fake_api == []


# A point outside the UK is refused before any web call.
def test_outside_uk(fake_api):
    result = crime.get_crime(40.7, -74.0)  # New York
    assert isinstance(result, ToolError)
    assert fake_api == []


# If the police API fails, the tool returns a ToolError instead of crashing.
def test_api_failure(monkeypatch):
    def broken_get_json(url):
        raise RuntimeError("gave up after 4 tries")

    monkeypatch.setattr(crime, "get_json", broken_get_json)

    result = crime.get_crime(53.19, -2.89)
    assert isinstance(result, ToolError)
    assert "gave up" in result.error
