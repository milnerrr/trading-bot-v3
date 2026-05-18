"""Unit tests for VWAP MR and EMA momentum strategies."""

import numpy as np
import pandas as pd

from core.fast_regime import FastRegimeName
from core.intraday_strategies.context import FeeAssumptions, StrategyContext
from core.intraday_strategies.ema_momentum import EMAMomentumStrategy
from core.intraday_strategies.vwap_mr import VWAPMeanReversionStrategy


def _trend_bars(n: int = 200, up: bool = True) -> pd.DataFrame:
    idx = pd.date_range("2024-01-01", periods=n, freq="5min", tz="UTC")
    step = 2.0 if up else -2.0
    c = 50_000 + np.arange(n) * step
    return pd.DataFrame(
        {
            "open": c,
            "high": c + 50,
            "low": c - 50,
            "close": c,
            "volume": np.full(n, 1e6),
        },
        index=idx,
    )


def test_vwap_mr_returns_none_in_bull_regime():
    strat = VWAPMeanReversionStrategy()
    ctx = StrategyContext(
        symbol="BTC/USD",
        bars_1m=_trend_bars(),
        bars_5m=_trend_bars(),
        fast_regime=FastRegimeName.BULL_TREND.value,
        fee_assumptions=FeeAssumptions(),
    )
    assert strat.evaluate(ctx) is None


def test_ema_momentum_returns_none_in_range():
    strat = EMAMomentumStrategy()
    ctx = StrategyContext(
        symbol="BTC/USD",
        bars_1m=_trend_bars(),
        bars_5m=_trend_bars(),
        fast_regime=FastRegimeName.RANGE_CRAB.value,
        fee_assumptions=FeeAssumptions(),
    )
    assert strat.evaluate(ctx) is None
