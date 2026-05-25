"""Historical and live market data helpers."""

from __future__ import annotations

from collections import deque
from datetime import datetime, timedelta
from typing import Any, Callable

import pandas as pd

try:  # pragma: no cover - integration only
    from alpaca.data.timeframe import TimeFrame
except ImportError:  # pragma: no cover
    TimeFrame = None

from src.utils.market_hours import NY_TZ, SESSION_OPEN, to_et


class MarketDataService:
    """Fetches SPY bars and maintains an intraday session bar buffer."""

    def __init__(self, alpaca_client: Any) -> None:
        self.alpaca_client = alpaca_client
        self.session_bars: deque[Any] = deque()
        self._session_date = None

    def get_historical_daily_bars(self, symbol: str, lookback_days: int) -> pd.DataFrame:
        end = datetime.now(NY_TZ)
        start = end - timedelta(days=max(lookback_days * 3, lookback_days + 10))
        timeframe = TimeFrame.Day if TimeFrame is not None else "1Day"
        bars = self.alpaca_client.get_historical_bars(symbol, timeframe, start, end)
        return bars.sort_values("timestamp").tail(lookback_days + 1).reset_index(drop=True)

    def get_historical_minute_bars(self, symbol: str, start_dt: datetime, end_dt: datetime) -> pd.DataFrame:
        timeframe = TimeFrame.Minute if TimeFrame is not None else "1Min"
        bars = self.alpaca_client.get_historical_bars(symbol, timeframe, start_dt, end_dt)
        return bars.sort_values("timestamp").reset_index(drop=True)

    def subscribe_minute_bars(self, symbol: str, callback: Callable[[Any], Any]) -> None:
        self.alpaca_client.data_stream.subscribe_bars(callback, symbol)

    def record_session_bar(self, bar: Any) -> None:
        timestamp = getattr(bar, "timestamp", None)
        bar_time = to_et(timestamp if timestamp is not None else datetime.now(NY_TZ))
        session_open = NY_TZ.localize(datetime.combine(bar_time.date(), SESSION_OPEN))
        if self._session_date != bar_time.date():
            self.session_bars.clear()
            self._session_date = bar_time.date()
        if bar_time >= session_open:
            self.session_bars.append(bar)

