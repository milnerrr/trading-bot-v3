"""Market hours helpers for regular US equity sessions."""

from __future__ import annotations

from datetime import datetime, time, timedelta

import pytz


NY_TZ = pytz.timezone("America/New_York")
SESSION_OPEN = time(9, 30)
FIRST_SIGNAL_TIME = time(10, 0)
LAST_ENTRY_TIME = time(15, 30)
SESSION_CLOSE = time(16, 0)


def _clock_now(clock=None):
    if clock is None:
        return None
    now_fn = getattr(clock, "now", None)
    if callable(now_fn):
        return now_fn()
    return None


def to_et(dt: datetime | None = None, clock=None) -> datetime:
    """Return an aware datetime in America/New_York."""
    if dt is None:
        dt = _clock_now(clock)
    if dt is None:
        return datetime.now(NY_TZ)
    if dt.tzinfo is None:
        return NY_TZ.localize(dt)
    return dt.astimezone(NY_TZ)


def _session_dt(day: datetime, session_time: time) -> datetime:
    return NY_TZ.localize(datetime.combine(day.date(), session_time))


def is_market_open(dt: datetime | None = None, clock=None) -> bool:
    now = to_et(dt, clock=clock)
    if now.weekday() >= 5:
        return False
    return _session_dt(now, SESSION_OPEN) <= now < _session_dt(now, SESSION_CLOSE)


def get_next_open(dt: datetime | None = None, clock=None) -> datetime:
    now = to_et(dt, clock=clock)
    candidate = _session_dt(now, SESSION_OPEN)
    if now < candidate and now.weekday() < 5:
        return candidate
    next_day = now + timedelta(days=1)
    while next_day.weekday() >= 5:
        next_day += timedelta(days=1)
    return _session_dt(next_day, SESSION_OPEN)


def get_today_close(dt: datetime | None = None, clock=None) -> datetime:
    now = to_et(dt, clock=clock)
    return _session_dt(now, SESSION_CLOSE)


def minutes_to_close(dt: datetime | None = None, clock=None) -> float:
    now = to_et(dt, clock=clock)
    return (get_today_close(now, clock=clock) - now).total_seconds() / 60.0


def is_signal_check_time(dt: datetime | None = None, clock=None) -> bool:
    now = to_et(dt, clock=clock)
    if not is_market_open(now, clock=clock) or now.time() < FIRST_SIGNAL_TIME:
        return False
    return now.second == 0 and now.minute in (0, 30)


def should_enter_today(dt: datetime | None = None, clock=None) -> bool:
    now = to_et(dt, clock=clock)
    return is_market_open(now, clock=clock) and now.time() <= LAST_ENTRY_TIME
