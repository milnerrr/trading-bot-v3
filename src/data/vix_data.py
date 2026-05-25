"""VIX spot and moving-average fetcher using yfinance."""

from __future__ import annotations

import logging
from datetime import datetime, timedelta, timezone

try:  # pragma: no cover - network calls are mocked in tests
    import yfinance as yf
except ImportError:  # pragma: no cover
    yf = None


LOGGER = logging.getLogger(__name__)


class VIXDataClient:
    """Fetches and caches VIX values without disrupting the trading loop."""

    def __init__(self, ttl_seconds: int = 300) -> None:
        self.ttl = timedelta(seconds=ttl_seconds)
        self._last_value: float | None = None
        self._last_fetch: datetime | None = None

    def get_vix_spot(self) -> float | None:
        now = datetime.now(timezone.utc)
        if self._last_value is not None and self._last_fetch is not None and now - self._last_fetch < self.ttl:
            return self._last_value
        try:
            if yf is None:
                raise ImportError("yfinance is not installed")
            history = yf.Ticker("^VIX").history(period="1d", interval="1m")
            value = float(history["Close"].dropna().iloc[-1])
            self._last_value = value
            self._last_fetch = now
            return value
        except Exception as exc:
            LOGGER.warning("VIX spot fetch failed: %s", exc)
            return self._last_value

    def get_vix_ma(self, period_days: int) -> float | None:
        try:
            if yf is None:
                raise ImportError("yfinance is not installed")
            history = yf.Ticker("^VIX").history(period=f"{period_days * 2}d", interval="1d")
            closes = history["Close"].dropna().tail(period_days)
            return float(closes.mean()) if not closes.empty else None
        except Exception as exc:
            LOGGER.warning("VIX moving-average fetch failed: %s", exc)
            return self._last_value

