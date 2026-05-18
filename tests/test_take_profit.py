"""Tests for take-profit generation in core.regime_strategies (P0-1)."""

from __future__ import annotations

from dataclasses import replace
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import pytest

import config
from core.regime_strategies import (
    Direction,
    HighVolDefensiveStrategy,
    LowVolBullStrategy,
    MidVolCautiousStrategy,
    compute_take_profit,
)
from hmm_engine import RegimeState


def _make_bars(n: int = 80, start_price: float = 100.0, vol: float = 0.5) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    closes = [start_price]
    for _ in range(n - 1):
        closes.append(max(closes[-1] + rng.normal(0.1, vol), 1.0))
    idx = pd.date_range("2024-01-01", periods=n, freq="D", tz="UTC")
    closes_s = pd.Series(closes, index=idx)
    return pd.DataFrame(
        {
            "open": closes_s,
            "high": closes_s + vol,
            "low": closes_s - vol,
            "close": closes_s,
            "volume": 1_000_000.0,
        },
        index=idx,
    )


def _make_regime_state(state_id: int = 0, prob: float = 0.7, n: int = 3) -> RegimeState:
    probs = np.zeros(n)
    probs[state_id] = prob
    probs[(state_id + 1) % n] = (1.0 - prob) / max(n - 1, 1)
    return RegimeState(
        label=f"LABEL_{state_id}",
        state_id=state_id,
        probability=prob,
        state_probabilities=probs,
        is_confirmed=True,
        consecutive_bars=3,
        uncertainty_size_multiplier=1.0,
        flickering=False,
    )


def test_compute_take_profit_atr_long() -> None:
    tp = compute_take_profit(entry_px=100.0, stop_px=95.0, atr=1.0, bucket="mid_vol", direction=Direction.LONG)
    assert tp is not None and tp > 100.0


def test_compute_take_profit_rr_long() -> None:
    cfg = config.ExecutionConfig()
    cfg.take_profit_mode = "rr"
    cfg.take_profit_rr_multiple = 2.0
    tp = compute_take_profit(
        entry_px=100.0,
        stop_px=95.0,
        atr=0.0,
        bucket="any",
        direction=Direction.LONG,
        execution_cfg=cfg,
    )
    assert tp is not None
    assert pytest.approx(tp, rel=1e-9) == 110.0  # 100 + 2 * (100-95)


def test_compute_take_profit_off() -> None:
    cfg = config.ExecutionConfig()
    cfg.take_profit_mode = "off"
    assert compute_take_profit(100.0, 95.0, 1.0, "mid_vol", Direction.LONG, execution_cfg=cfg) is None


def test_compute_take_profit_short() -> None:
    cfg = config.ExecutionConfig()
    cfg.take_profit_mode = "rr"
    cfg.take_profit_rr_multiple = 2.0
    tp = compute_take_profit(100.0, 105.0, 0.0, "mid_vol", Direction.SHORT, execution_cfg=cfg)
    assert tp is not None
    assert pytest.approx(tp, rel=1e-9) == 90.0  # 100 - 2 * (105-100)


def test_compute_take_profit_atr_zero_returns_none() -> None:
    cfg = config.ExecutionConfig()
    cfg.take_profit_mode = "atr"
    assert compute_take_profit(100.0, 95.0, 0.0, "mid_vol", Direction.LONG, execution_cfg=cfg) is None


def _breakout_strategy_cfg():
    return replace(config.STRATEGY, entry_mode=replace(config.STRATEGY.entry_mode, mode="breakout"))


def test_low_vol_strategy_emits_take_profit() -> None:
    bars = _make_bars(80)
    strat = LowVolBullStrategy(_breakout_strategy_cfg())
    sig = strat.generate_signal("X", bars, _make_regime_state(0), regime_name="LOW")
    assert sig is not None
    assert sig.take_profit is not None
    assert sig.take_profit > sig.entry_price
    # stop must be below entry
    assert sig.stop_loss < sig.entry_price


def test_mid_vol_strategy_emits_take_profit() -> None:
    bars = _make_bars(80)
    strat = MidVolCautiousStrategy(_breakout_strategy_cfg())
    sig = strat.generate_signal("X", bars, _make_regime_state(1), regime_name="MID")
    assert sig is not None
    assert sig.take_profit is not None
    assert sig.take_profit > sig.entry_price


def test_high_vol_strategy_emits_take_profit() -> None:
    bars = _make_bars(80)
    strat = HighVolDefensiveStrategy()
    sig = strat.generate_signal("X", bars, _make_regime_state(2), regime_name="HIGH")
    assert sig is not None
    assert sig.take_profit is not None
    assert sig.take_profit > sig.entry_price


def test_strategies_respect_off_mode() -> None:
    original = config.EXECUTION.take_profit_mode
    config.EXECUTION.take_profit_mode = "off"
    try:
        bars = _make_bars(80)
        strat = LowVolBullStrategy(_breakout_strategy_cfg())
        sig = strat.generate_signal("X", bars, _make_regime_state(0), regime_name="LOW")
        assert sig is not None
        assert sig.take_profit is None
    finally:
        config.EXECUTION.take_profit_mode = original
