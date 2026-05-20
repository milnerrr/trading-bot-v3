"""EMA momentum exit helpers for live/backtest."""

from __future__ import annotations

from typing import Optional, Tuple

import pandas as pd

from core.intraday_strategies.indicators import atr as calc_atr
from core.intraday_strategies.indicators import col, ema


def ema_crossed_down(close: pd.Series, *, fast: int, slow: int) -> bool:
    e_fast = ema(close, int(fast))
    e_slow = ema(close, int(slow))
    if len(e_fast) < 2:
        return False
    return float(e_fast.iloc[-2]) >= float(e_slow.iloc[-2]) and float(e_fast.iloc[-1]) < float(e_slow.iloc[-1])


def projected_edge_pct(atr_now: float, entry_px: float, atr_multiple: float) -> float:
    if entry_px <= 0:
        return 0.0
    return float(atr_multiple) * float(atr_now) / float(entry_px)


def trailing_stop_update(
    *,
    peak_price: float,
    close_px: float,
    atr_now: float,
    trailing_atr_multiple: float,
    current_stop: float,
) -> Tuple[float, float]:
    """Return (new_peak, ratcheted_stop)."""
    peak = max(float(peak_price), float(close_px))
    candidate = peak - float(trailing_atr_multiple) * float(atr_now)
    new_stop = max(float(current_stop), float(candidate))
    return peak, new_stop


def atr_from_bars(df: pd.DataFrame) -> float:
    h = col(df, "high")
    l = col(df, "low")
    c = col(df, "close")
    return float(calc_atr(h, l, c, 14).iloc[-1])
