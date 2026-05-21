"""Unit tests for BB-Keltner squeeze strategy."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from core.fast_regime import FastRegimeName
from core.intraday_strategies.bb_squeeze import BBSqueezeStrategy
from core.intraday_strategies.context import FeeAssumptions, StrategyContext
from core.intraday_strategies.indicators import bollinger_bands, keltner_channel
from core.regime_strategies import Direction


def _bars(n: int = 80) -> pd.DataFrame:
    idx = pd.date_range("2026-01-01", periods=n, freq="5min", tz="UTC")
    close = 100.0 + np.linspace(0.0, 4.0, n)
    close[-2] = 103.0
    close[-1] = 105.0
    return pd.DataFrame(
        {
            "open": close - 0.2,
            "high": close + 0.5,
            "low": close - 0.5,
            "close": close,
            "volume": np.r_[np.full(n - 1, 1000.0), 3000.0],
        },
        index=idx,
    )


def _cfg(**overrides):
    base = {
        "enabled": True,
        "bb_period": 20,
        "bb_stddev": 2.0,
        "kc_period": 20,
        "kc_atr_period": 20,
        "kc_atr_multiple": 1.5,
        "rsi_period": 14,
        "rsi_min": 50.0,
        "volume_lookback": 10,
        "volume_multiple": 2.0,
        "min_atr_pct": 0.001,
        "atr_stop_multiple": 1.5,
        "atr_tp_multiple": 2.0,
        "position_size_pct": 0.03,
        "cooldown_bars_after_stop": 12,
        "max_hold_bars": 48,
        "allowed_regimes": (FastRegimeName.BULL_TREND.value, FastRegimeName.VOLATILE_TRANSITION.value),
        "require_close_above_prior_high": False,
        "require_bb_middle_slope_positive": False,
        "require_price_above_vwap": False,
        "use_squeeze_base_stop": False,
        "enable_trailing_atr": False,
        "trailing_atr_multiple": 1.5,
        "trail_after_atr_multiple": 1.0,
    }
    base.update(overrides)
    return SimpleNamespace(**base)


class _DiagnosticsStub:
    def __init__(self) -> None:
        self.counts = {}

    def inc(self, strategy_id: str, counter_name: str, amount: int = 1) -> None:
        key = (strategy_id, counter_name)
        self.counts[key] = int(self.counts.get(key, 0)) + int(amount)


def _patch_valid_indicators(monkeypatch: pytest.MonkeyPatch, bars: pd.DataFrame) -> None:
    import core.intraday_strategies.bb_squeeze as bb_mod

    bb = pd.DataFrame(
        {
            "bb_upper": np.full(len(bars), 102.0),
            "bb_middle": np.linspace(100.0, 101.0, len(bars)),
            "bb_lower": np.full(len(bars), 98.0),
        },
        index=bars.index,
    )
    bb.iloc[-1, bb.columns.get_loc("bb_upper")] = 104.0
    bb.iloc[-1, bb.columns.get_loc("bb_lower")] = 96.0
    kc = pd.DataFrame(
        {
            "kc_upper": np.full(len(bars), 103.0),
            "kc_middle": np.full(len(bars), 100.0),
            "kc_lower": np.full(len(bars), 97.0),
            "kc_atr": np.full(len(bars), 1.0),
        },
        index=bars.index,
    )
    monkeypatch.setattr(bb_mod, "bollinger_bands", lambda *_args, **_kwargs: bb.copy())
    monkeypatch.setattr(bb_mod, "keltner_channel", lambda *_args, **_kwargs: kc.copy())
    monkeypatch.setattr(bb_mod, "calc_atr", lambda *_args, **_kwargs: pd.Series(1.0, index=bars.index))
    monkeypatch.setattr(bb_mod, "calc_rsi", lambda *_args, **_kwargs: pd.Series(60.0, index=bars.index))
    monkeypatch.setattr(bb_mod, "has_minimum_reward_after_fees", lambda *_args, **_kwargs: True)


def _ctx(bars: pd.DataFrame, *, regime: str = FastRegimeName.BULL_TREND.value, diag=None) -> StrategyContext:
    return StrategyContext(
        symbol="BTC/USD",
        bars_1m=bars,
        bars_5m=bars,
        fast_regime=regime,
        fee_assumptions=FeeAssumptions(),
        bar_timestamp=bars.index[-1],
        extra={"strategy_diagnostics": diag} if diag is not None else {},
    )


def test_bollinger_and_keltner_indicator_helpers():
    bars = _bars()
    close = bars["close"]
    bb = bollinger_bands(close, window=20, window_dev=2.0)
    assert bb["bb_middle"].iloc[-1] == pytest.approx(close.iloc[-20:].mean())
    assert bb["bb_upper"].iloc[-1] > bb["bb_middle"].iloc[-1] > bb["bb_lower"].iloc[-1]

    kc = keltner_channel(bars["high"], bars["low"], close, ema_window=20, atr_window=20, atr_multiple=1.5)
    assert kc["kc_upper"].iloc[-1] - kc["kc_lower"].iloc[-1] == pytest.approx(3.0 * kc["kc_atr"].iloc[-1])


def test_emits_long_signal_on_valid_squeeze_release(monkeypatch: pytest.MonkeyPatch):
    bars = _bars()
    _patch_valid_indicators(monkeypatch, bars)
    diag = _DiagnosticsStub()

    sig = BBSqueezeStrategy(_cfg()).evaluate(_ctx(bars, diag=diag))

    assert sig is not None
    assert sig.direction == Direction.LONG
    assert sig.strategy_name == "bb_keltner_squeeze"
    assert sig.metadata["intraday_strategy_id"] == "bb_keltner_squeeze"
    assert sig.metadata["squeeze_released"] is True
    assert sig.metadata["bb_width"] == pytest.approx(8.0)
    assert sig.metadata["kc_width"] == pytest.approx(6.0)
    assert sig.stop_loss == pytest.approx(103.5)
    assert sig.take_profit == pytest.approx(107.0)
    assert sig.metadata["max_hold_bars"] == 48
    assert diag.counts[("bb_keltner_squeeze", "squeeze_release_pass")] == 1
    assert diag.counts[("bb_keltner_squeeze", "signal_emitted")] == 1


def test_does_not_emit_without_squeeze_release(monkeypatch: pytest.MonkeyPatch):
    bars = _bars()
    _patch_valid_indicators(monkeypatch, bars)
    import core.intraday_strategies.bb_squeeze as bb_mod

    bb = bb_mod.bollinger_bands(bars["close"])
    bb["bb_upper"] = 102.0
    bb["bb_lower"] = 98.0
    monkeypatch.setattr(bb_mod, "bollinger_bands", lambda *_args, **_kwargs: bb)

    assert BBSqueezeStrategy(_cfg()).evaluate(_ctx(bars)) is None


def test_does_not_emit_when_close_below_upper_band(monkeypatch: pytest.MonkeyPatch):
    bars = _bars()
    _patch_valid_indicators(monkeypatch, bars)
    import core.intraday_strategies.bb_squeeze as bb_mod

    bb = bb_mod.bollinger_bands(bars["close"])
    bb.iloc[-1, bb.columns.get_loc("bb_upper")] = 106.0
    monkeypatch.setattr(bb_mod, "bollinger_bands", lambda *_args, **_kwargs: bb)

    assert BBSqueezeStrategy(_cfg()).evaluate(_ctx(bars)) is None


def test_does_not_emit_when_rsi_below_threshold(monkeypatch: pytest.MonkeyPatch):
    bars = _bars()
    _patch_valid_indicators(monkeypatch, bars)
    import core.intraday_strategies.bb_squeeze as bb_mod

    monkeypatch.setattr(bb_mod, "calc_rsi", lambda *_args, **_kwargs: pd.Series(49.0, index=bars.index))

    assert BBSqueezeStrategy(_cfg()).evaluate(_ctx(bars)) is None


def test_does_not_emit_when_volume_below_threshold(monkeypatch: pytest.MonkeyPatch):
    bars = _bars()
    bars.iloc[-1, bars.columns.get_loc("volume")] = 1500.0
    _patch_valid_indicators(monkeypatch, bars)

    assert BBSqueezeStrategy(_cfg()).evaluate(_ctx(bars)) is None


def test_does_not_emit_when_regime_is_range_crab(monkeypatch: pytest.MonkeyPatch):
    bars = _bars()
    _patch_valid_indicators(monkeypatch, bars)

    assert BBSqueezeStrategy(_cfg()).evaluate(_ctx(bars, regime=FastRegimeName.RANGE_CRAB.value)) is None


def test_does_not_emit_when_fee_edge_gate_fails(monkeypatch: pytest.MonkeyPatch):
    bars = _bars()
    _patch_valid_indicators(monkeypatch, bars)
    import core.intraday_strategies.bb_squeeze as bb_mod

    monkeypatch.setattr(bb_mod, "has_minimum_reward_after_fees", lambda *_args, **_kwargs: False)

    assert BBSqueezeStrategy(_cfg()).evaluate(_ctx(bars)) is None
