"""Fast intraday regime classifier (ADX / ATR / VWAP on 5m bars)."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import List, Optional

import pandas as pd

from core.intraday_strategies.indicators import adx as calc_adx
from core.intraday_strategies.indicators import atr as calc_atr
from core.intraday_strategies.indicators import col, rolling_vwap_24h


class FastRegimeName(str, Enum):
    BULL_TREND = "BullTrend"
    BEAR_TREND = "BearTrend"
    RANGE_CRAB = "RangeCrab"
    VOLATILE_TRANSITION = "VolatileTransition"
    NEUTRAL = "Neutral"


@dataclass
class FastRegimeConfig:
    adx_trend_threshold: float = 25.0
    adx_range_threshold: float = 20.0
    atr_volatile_mult: float = 2.0
    range_atr_contract_mult: float = 1.0
    persistence_bars: int = 3
    min_bars: int = 30


@dataclass
class FastRegimeState:
    active: FastRegimeName = FastRegimeName.NEUTRAL
    raw: FastRegimeName = FastRegimeName.NEUTRAL
    pending: Optional[FastRegimeName] = None
    pending_count: int = 0
    history: List[FastRegimeName] = field(default_factory=list)


def classify_raw_regime(
    bars_5m: pd.DataFrame,
    cfg: Optional[FastRegimeConfig] = None,
) -> FastRegimeName:
    """Classify the latest closed 5m bar (no persistence)."""
    cfg = cfg or FastRegimeConfig()
    if bars_5m is None or len(bars_5m) < cfg.min_bars:
        return FastRegimeName.NEUTRAL

    high = col(bars_5m, "high")
    low = col(bars_5m, "low")
    close = col(bars_5m, "close")
    adx_val = float(calc_adx(high, low, close, 14).iloc[-1])
    atr_series = calc_atr(high, low, close, 14)
    atr_now = float(atr_series.iloc[-1])
    atr_mean = float(atr_series.rolling(20, min_periods=20).mean().iloc[-1])
    if not (atr_mean > 0):
        return FastRegimeName.NEUTRAL

    vwap = rolling_vwap_24h(bars_5m)
    px = float(close.iloc[-1])
    vwap_now = float(vwap.iloc[-1])

    if atr_now > cfg.atr_volatile_mult * atr_mean:
        return FastRegimeName.VOLATILE_TRANSITION

    if adx_val > cfg.adx_trend_threshold and px > vwap_now and atr_now >= atr_mean:
        return FastRegimeName.BULL_TREND
    if adx_val > cfg.adx_trend_threshold and px < vwap_now and atr_now >= atr_mean:
        return FastRegimeName.BEAR_TREND
    if adx_val < cfg.adx_range_threshold and atr_now <= cfg.range_atr_contract_mult * atr_mean:
        return FastRegimeName.RANGE_CRAB

    return FastRegimeName.NEUTRAL


class FastRegimeClassifier:
    """Stateful classifier with N-bar persistence before switching active regime."""

    def __init__(self, cfg: Optional[FastRegimeConfig] = None) -> None:
        self.cfg = cfg or FastRegimeConfig()
        self.state = FastRegimeState()

    def update(self, bars_5m: pd.DataFrame) -> FastRegimeState:
        raw = classify_raw_regime(bars_5m, self.cfg)
        self.state.raw = raw
        self.state.history.append(raw)

        if raw == self.state.active:
            self.state.pending = None
            self.state.pending_count = 0
            return self.state

        if raw == self.state.pending:
            self.state.pending_count += 1
        else:
            self.state.pending = raw
            self.state.pending_count = 1

        if self.state.pending_count >= self.cfg.persistence_bars:
            self.state.active = raw
            self.state.pending = None
            self.state.pending_count = 0

        return self.state

    @property
    def active_name(self) -> str:
        return str(self.state.active.value)
