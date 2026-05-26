"""Deterministic clock for bar-by-bar backtest replay."""

from __future__ import annotations

from datetime import datetime

from src.utils.market_hours import is_market_open, is_signal_check_time, minutes_to_close, should_enter_today, to_et


class BacktestClock:
    """Clock implementation that exposes simulated exchange-local time."""

    def __init__(self, timezone: str = "America/New_York") -> None:
        self.timezone = timezone
        self._current_time: datetime | None = None

    def set_time(self, dt: datetime) -> None:
        self._current_time = to_et(dt)

    def now(self) -> datetime:
        if self._current_time is None:
            raise RuntimeError("BacktestClock time has not been initialised")
        return self._current_time

    def today(self):
        return self.now().date()

    def is_market_open(self) -> bool:
        return is_market_open(clock=self)

    def minutes_to_close(self) -> float:
        return minutes_to_close(clock=self)

    def is_signal_check_time(self) -> bool:
        return is_signal_check_time(clock=self)

    def should_enter_today(self) -> bool:
        return should_enter_today(clock=self)
