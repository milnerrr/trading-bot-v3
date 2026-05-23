"""Research calendar windows for BTC/USD event studies."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from typing import List, Tuple

import pandas as pd


@dataclass(frozen=True)
class ResearchWindow:
    name: str
    start: datetime
    end: datetime
    split: str  # "development" | "validation"


def _dt(y: int, m: int, d: int, hour: int = 0, minute: int = 0) -> datetime:
    return datetime(y, m, d, hour, minute, tzinfo=timezone.utc)


def _end_of_day(y: int, m: int, d: int) -> datetime:
    return _dt(y, m, d, 23, 59)


DEVELOPMENT_WINDOWS: Tuple[ResearchWindow, ...] = (
    ResearchWindow("2024_q1", _dt(2024, 1, 1), _end_of_day(2024, 3, 31), "development"),
    ResearchWindow("2024_q3", _dt(2024, 7, 1), _end_of_day(2024, 9, 30), "development"),
    ResearchWindow("2025_q1", _dt(2025, 1, 1), _end_of_day(2025, 3, 31), "development"),
    ResearchWindow(
        "2026_02_18_to_2026_05_18",
        _dt(2026, 2, 18),
        _end_of_day(2026, 5, 18),
        "development",
    ),
)

VALIDATION_WINDOWS: Tuple[ResearchWindow, ...] = (
    ResearchWindow("2024_q2", _dt(2024, 4, 1), _end_of_day(2024, 6, 30), "validation"),
    ResearchWindow("2024_q4", _dt(2024, 10, 1), _end_of_day(2024, 12, 31), "validation"),
    ResearchWindow("2025_q2", _dt(2025, 4, 1), _end_of_day(2025, 6, 30), "validation"),
    ResearchWindow("2025_q4", _dt(2025, 10, 1), _end_of_day(2025, 12, 31), "validation"),
)

ALL_WINDOWS: Tuple[ResearchWindow, ...] = DEVELOPMENT_WINDOWS + VALIDATION_WINDOWS


def full_data_span() -> Tuple[datetime, datetime]:
    starts = [w.start for w in ALL_WINDOWS]
    ends = [w.end for w in ALL_WINDOWS]
    return min(starts), max(ends)


def tag_window(ts: pd.Timestamp) -> Tuple[str, str]:
    """Return (window_name, window_split) for a bar timestamp."""
    if ts.tzinfo is None:
        ts = ts.tz_localize("UTC")
    else:
        ts = ts.tz_convert("UTC")
    for w in ALL_WINDOWS:
        if w.start <= ts.to_pydatetime() <= w.end:
            return w.name, w.split
    return "outside", "outside"


def tag_windows_series(index: pd.DatetimeIndex) -> pd.DataFrame:
    names: List[str] = []
    splits: List[str] = []
    for ts in index:
        n, s = tag_window(ts)
        names.append(n)
        splits.append(s)
    return pd.DataFrame({"window_name": names, "window_split": splits}, index=index)


def window_mask(index: pd.DatetimeIndex, window: ResearchWindow) -> pd.Series:
    idx = pd.DatetimeIndex(index).tz_convert("UTC")
    start = pd.Timestamp(window.start, tz="UTC")
    end = pd.Timestamp(window.end, tz="UTC")
    return (idx >= start) & (idx <= end)
