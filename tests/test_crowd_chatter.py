"""crowd_chatter signal against a mocked AssetFeed API (no network, no real key)."""

from __future__ import annotations

import math
from datetime import date, timedelta

import httpx
import polars as pl
import pytest
from screener.engine.ranking import compute_composite_score

from signals import crowd_chatter
from signals.crowd_chatter import CrowdChatterSignal, chatter_score

# The free data is late: the newest day can be the day before yesterday.
END = date.today() - timedelta(days=2)


def week(end: date = END, weekday=100, weekend=10, latest_weekday=None) -> list[dict]:
    """Seven days ending at `end`, quiet at the weekend."""
    days = [end - timedelta(days=n) for n in range(6, -1, -1)]
    series = [
        {"date": str(d), "value": weekday if d.weekday() < 5 else weekend} for d in days
    ]
    if latest_weekday is not None:
        last = max(i for i, d in enumerate(days) if d.weekday() < 5)
        series[last]["value"] = latest_weekday
    return series


def reply(series: list[dict]) -> httpx.Response:
    return httpx.Response(200, json={"success": True, "data": {"series": series}})


@pytest.fixture
def live(monkeypatch, tmp_path):
    monkeypatch.setenv("ASSETFEED_API_KEY", "test-key")
    monkeypatch.setenv("ASSETFEED_LIVE", "1")
    monkeypatch.delenv("ASSETFEED_MAX_TICKERS", raising=False)
    monkeypatch.setattr(crowd_chatter, "CACHE_FILE", tmp_path / "chatter.json")


def signal_with(handler) -> CrowdChatterSignal:
    signal = CrowdChatterSignal()
    signal.transport = httpx.MockTransport(handler)
    return signal


@pytest.mark.parametrize("shift", range(7))
def test_quiet_weekend_is_not_a_signal(shift):
    end = date(2026, 3, 2) + timedelta(days=shift)  # Monday..Sunday
    assert chatter_score(week(end)) == pytest.approx(0.0)
    spike = chatter_score(week(end, latest_weekday=400))
    assert spike == pytest.approx(math.log2(401 / 101))


def test_null_day_is_skipped_not_zero():
    series = week(date(2026, 3, 6))  # Friday
    series[-1]["value"] = None
    series[-3]["value"] = None
    assert chatter_score(series) is None  # only 3 weekdays left: too few to compare
    series[-3]["value"] = 100
    assert chatter_score(series) == pytest.approx(0.0)


def test_thin_data_gives_no_score():
    assert chatter_score([]) is None
    assert chatter_score(week(weekday=2, weekend=0, latest_weekday=9)) is None


def test_scores_and_request(live):
    seen = []

    def handler(request):
        seen.append(request)
        ticker = request.url.params["identifier"]
        if ticker == "GONE":
            return httpx.Response(422, json={"success": False})
        return reply(week(latest_weekday=400 if ticker == "LOUD" else 100))

    df = pl.DataFrame({"ticker": ["CALM", "LOUD", "GONE"]})
    signal = signal_with(handler)
    calm, loud, gone = signal.compute(df).to_list()

    assert calm == pytest.approx(0.0)
    assert loud > 1.5
    assert gone is None
    assert seen[0].headers["authorization"] == "Bearer test-key"
    assert dict(seen[0].url.params) == {
        "class": "stock", "identifier": "CALM", "kind": "mentions", "days": "7",
    }
    z = compute_composite_score(df, [(signal, 1.0)])["composite_score"].to_list()
    assert z[1] > z[2] > z[0]  # no data is neutral
    assert len(seen) == 3  # second run came from the day's cache


def test_only_largest_caps_are_requested(live, monkeypatch):
    monkeypatch.setenv("ASSETFEED_MAX_TICKERS", "1")
    seen = []

    def handler(request):
        seen.append(request.url.params["identifier"])
        return reply(week())

    df = pl.DataFrame({"ticker": ["SMALL", "BIG"], "market_cap": [1.0, 9.0]})
    assert signal_with(handler).compute(df).to_list() == [None, 0.0]
    assert seen == ["BIG"]


@pytest.mark.parametrize("status", [401, 429, 500])
def test_stops_after_a_failed_request(live, status):
    seen = []

    def handler(request):
        seen.append(request)
        return httpx.Response(status, json={"success": False})

    df = pl.DataFrame({"ticker": ["A", "B", "C"]})
    assert signal_with(handler).compute(df).to_list() == [None, None, None]
    assert len(seen) == 1


@pytest.mark.parametrize("missing", ["ASSETFEED_API_KEY", "ASSETFEED_LIVE"])
def test_neutral_and_silent_on_the_network_unless_opted_in(live, monkeypatch, missing):
    monkeypatch.delenv(missing)

    def handler(request):
        raise AssertionError("no request expected")

    df = pl.DataFrame({"ticker": ["A", "B"]})
    assert signal_with(handler).compute(df).to_list() == [None, None]


@pytest.mark.parametrize(
    "status,text",
    [
        (401, "the API key was rejected"),
        (402, "the request limit of the key is reached"),
        (403, "the key does not allow 7 days of history"),
        (429, "the request limit of the key is reached"),
    ],
)
def test_key_and_limit_failures_are_named(live, caplog, status, text):
    signal = signal_with(lambda request: httpx.Response(status))

    signal.compute(pl.DataFrame({"ticker": ["AAPL"]}))

    assert f"crowd_chatter: {text}" in caplog.text


@pytest.mark.parametrize("value,days", [(None, "7"), ("30", "30"), ("11", "7"), ("abc", "7")])
def test_days_setting(live, monkeypatch, value, days):
    if value is None:
        monkeypatch.delenv("ASSETFEED_DAYS", raising=False)
    else:
        monkeypatch.setenv("ASSETFEED_DAYS", value)
    asked = []

    def handler(request):
        asked.append(request.url.params["days"])
        return reply(week())

    signal_with(handler).compute(pl.DataFrame({"ticker": ["AAPL"]}))

    assert asked == [days]


def test_a_new_days_setting_is_not_answered_from_the_cache(live, monkeypatch):
    asked = []

    def handler(request):
        asked.append(request.url.params["days"])
        return reply(week())

    df = pl.DataFrame({"ticker": ["AAPL"]})
    signal_with(handler).compute(df)
    monkeypatch.setenv("ASSETFEED_DAYS", "30")
    signal_with(handler).compute(df)

    assert asked == ["7", "30"]


def test_thirty_tickers_by_default(live):
    asked = []

    def handler(request):
        asked.append(request.url.params["identifier"])
        return reply(week())

    signal_with(handler).compute(pl.DataFrame({"ticker": [f"T{i}" for i in range(40)]}))

    assert len(asked) == 30
