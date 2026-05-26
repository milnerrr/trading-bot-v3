"""Tests for BacktestClock and clock-aware market hours helpers."""

from __future__ import annotations

from datetime import datetime

import pytz

from src.backtest.backtest_clock import BacktestClock
from src.utils.market_hours import is_signal_check_time, minutes_to_close, should_enter_today


NY_TZ = pytz.timezone("America/New_York")


def _et(hour: int, minute: int, second: int = 0) -> datetime:
    return NY_TZ.localize(datetime(2026, 1, 5, hour, minute, second))


def test_clock_reports_market_open_and_close_distance():
    clock = BacktestClock()
    clock.set_time(_et(10, 0))
    assert clock.is_market_open() is True
    assert abs(clock.minutes_to_close() - 360.0) < 0.001


def test_clock_signal_check_time_on_half_hour_boundaries():
    clock = BacktestClock()
    clock.set_time(_et(10, 30))
    assert clock.is_signal_check_time() is True
    clock.set_time(_et(10, 31))
    assert clock.is_signal_check_time() is False


def test_clock_entry_cutoff_behavior():
    clock = BacktestClock()
    clock.set_time(_et(15, 30))
    assert clock.should_enter_today() is True
    clock.set_time(_et(15, 31))
    assert clock.should_enter_today() is False


def test_market_hours_helpers_accept_clock_argument():
    clock = BacktestClock()
    clock.set_time(_et(11, 0))
    assert is_signal_check_time(clock=clock) is True
    assert should_enter_today(clock=clock) is True
    assert minutes_to_close(clock=clock) > 0
