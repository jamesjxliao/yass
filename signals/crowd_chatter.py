"""Crowd chatter: is a ticker talked about more than it usually is?

Daily mention counts come from AssetFeed (https://assetfeed.com/market-data/api?utm_source=github&utm_medium=pr&utm_campaign=integrations&utm_content=yass).
The score is log2 of the latest weekday's count over the mean of the earlier
weekdays of the days asked for (7, or ASSETFEED_DAYS). Weekends are left out:
stock talk drops sharply then.
A ticker with no score stays null, which the composite treats as neutral.

Live screens only. compute() gets no as-of date, so it cannot tell a backtest (or
``screen --as-of``) from today's screen, and would score the past with this week's
posts. The signal stays neutral unless both ASSETFEED_API_KEY and ASSETFEED_LIVE=1
are set in the process environment (``.env`` is not read).

It makes one request per ticker, for the ASSETFEED_MAX_TICKERS (default 30)
largest market caps left after filtering, and keeps the replies for the day in
``data/``.
"""

from __future__ import annotations

import json
import logging
import math
import os
from datetime import date
from pathlib import Path

import httpx
import polars as pl

logger = logging.getLogger(__name__)

API_URL = "https://api.assetfeed.com/api/v2/get_chart_data"
CACHE_FILE = Path(__file__).resolve().parent.parent / "data" / "assetfeed_chatter.json"
DAYS = 7
ALLOWED_DAYS = (3, 7, 14, 30, 90, 180, 365)
DEFAULT_MAX_TICKERS = 30
MIN_EARLIER_DAYS = 3
MIN_USUAL_MENTIONS = 10  # below this a handful of posts looks like a spike


def chatter_score(series: list[dict]) -> float | None:
    """log2(latest weekday / usual weekday), or None if there is too little to compare."""
    weekdays = sorted(
        (point["date"], point["value"])
        for point in series
        if point["value"] is not None and date.fromisoformat(point["date"]).weekday() < 5
    )
    if len(weekdays) <= MIN_EARLIER_DAYS:
        return None
    *earlier, (_, latest) = weekdays
    usual = sum(value for _, value in earlier) / len(earlier)
    if usual < MIN_USUAL_MENTIONS:
        return None
    return math.log2((latest + 1) / (usual + 1))


def history_days() -> int:
    """ASSETFEED_DAYS, or 7 when unset or not a supported number."""
    try:
        days = int(os.environ.get("ASSETFEED_DAYS") or DAYS)
    except ValueError:
        return DAYS
    return days if days in ALLOWED_DAYS else DAYS


def _explain(error: Exception) -> str:
    """Name the failures that the owner of the key can act on."""
    if not isinstance(error, httpx.HTTPStatusError):
        return f"the request failed ({type(error).__name__})"
    status = error.response.status_code
    if status == 401:
        return "the API key was rejected"
    if status == 403:
        return f"the key does not allow {history_days()} days of history"
    if status in (402, 429):
        return "the request limit of the key is reached"
    return f"the request failed (HTTP {status})"


def _load_cache(days: int) -> dict[str, list[dict]]:
    try:
        cached = json.loads(CACHE_FILE.read_text(encoding="utf-8"))
        fresh = cached["day"] == str(date.today()) and cached["days"] == days
        return cached["series"] if fresh else {}
    except (OSError, ValueError, KeyError, TypeError):
        return {}


def _save_cache(series: dict[str, list[dict]], days: int) -> None:
    try:
        CACHE_FILE.parent.mkdir(parents=True, exist_ok=True)
        CACHE_FILE.write_text(
            json.dumps({"day": str(date.today()), "days": days, "series": series}),
            encoding="utf-8",
        )
    except OSError as e:
        logger.warning("crowd_chatter: could not write cache: %s", e)


def _fetch(client: httpx.Client, ticker: str, days: int) -> list[dict]:
    """Return the ticker's daily mention series ([] if the API has none for it)."""
    response = client.get(
        API_URL,
        params={"class": "stock", "identifier": ticker, "kind": "mentions", "days": days},
    )
    if response.status_code in (400, 404, 422):
        return []
    response.raise_for_status()
    return response.json()["data"]["series"]


class CrowdChatterSignal:
    name = "crowd_chatter"
    description = "Mentions vs the ticker's own usual level (AssetFeed, live screens only)"
    higher_is_better = True
    transport: httpx.BaseTransport | None = None  # tests swap in a mock

    def compute(self, df: pl.DataFrame) -> pl.Series:
        scores: list[float | None] = [None] * len(df)
        key = os.environ.get("ASSETFEED_API_KEY")
        if not key or os.environ.get("ASSETFEED_LIVE") != "1":
            logger.warning(
                "crowd_chatter is neutral: set ASSETFEED_API_KEY and ASSETFEED_LIVE=1 "
                "for a live screen (never for a backtest)."
            )
            return pl.Series(scores, dtype=pl.Float64)

        tickers = df["ticker"].to_list()
        order = list(range(len(tickers)))
        if "market_cap" in df.columns:
            caps = df["market_cap"].to_list()
            order.sort(key=lambda i: caps[i] or 0, reverse=True)
        limit = int(os.environ.get("ASSETFEED_MAX_TICKERS", DEFAULT_MAX_TICKERS))

        days = history_days()
        cache = _load_cache(days)
        failed = False
        with httpx.Client(
            headers={"Authorization": f"Bearer {key}"}, timeout=15.0, transport=self.transport
        ) as client:
            for i in order[:limit]:
                ticker = tickers[i]
                try:
                    if ticker not in cache:
                        if failed:
                            continue
                        cache[ticker] = _fetch(client, ticker, days)
                    scores[i] = chatter_score(cache[ticker])
                except (httpx.HTTPError, ValueError, KeyError, TypeError) as e:
                    failed = True
                    logger.warning(
                        "crowd_chatter: %s (ticker %s), no more requests this run",
                        _explain(e),
                        ticker,
                    )
        _save_cache(cache, days)
        return pl.Series(scores, dtype=pl.Float64)
