"""Unit tests for Donchian breakout strategy."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from core.fast_regime import FastRegimeName
from core.intraday_strategies.context import CooldownState, FeeAssumptions, OpenPositionState, StrategyContext
from core.intraday_strategies.donchian_breakout import DonchianBreakoutStrategy
from core.intraday_strategies.indicators import donchian_channel
from core.intraday_strategies.metadata import metadata_complete
from core.regime_strategies import Direction


def _bars(n: int = 90) -> pd.DataFrame:
    idx = pd.date_range("2026-01-01", periods=n, freq="5min", tz="UTC")
    close = 100.0 + np.linspace(0.0, 4.0, n)
    close[-1] = 106.0
    return pd.DataFrame(
        {
            "open": close - 0.2,
            "high": close + 0.5,
            "low": close - 0.5,
            "close": close,
            "volume": np.r_[np.full(n - 1, 1000.0), 1500.0],
        },
        index=idx,
    )


def _cfg(**overrides):
    base = {
        "enabled": True,
        "lookback_bars": 48,
        "use_close_channel": True,
        "allowed_regimes": (FastRegimeName.BULL_TREND.value, FastRegimeName.VOLATILE_TRANSITION.value),
        "trend_filter": "vwap_or_ema50",
        "volume_lookback": 20,
        "volume_multiple": 1.0,
        "atr_period": 14,
        "atr_mean_period": 20,
        "atr_expansion_min": 1.0,
        "atr_expansion_max": 3.0,
        "confirmation_mode": "immediate_close",
        "retest_max_bars": 6,
        "stop_mode": "atr_stop",
        "atr_stop_multiple": 1.5,
        "stop_buffer_atr": 0.25,
        "exit_mode": "atr_tp",
        "atr_tp_multiple": 2.5,
        "position_size_pct": 0.03,
        "enable_trailing_atr": False,
        "trailing_atr_multiple": 1.5,
        "trail_after_atr_multiple": 1.0,
        "max_hold_bars": 96,
        "cooldown_bars_after_stop": 12,
    }
    base.update(overrides)
    return SimpleNamespace(**base)


class _DiagnosticsStub:
    def __init__(self) -> None:
        self.counts = {}

    def inc(self, strategy_id: str, counter_name: str, amount: int = 1) -> None:
        key = (strategy_id, counter_name)
        self.counts[key] = int(self.counts.get(key, 0)) + int(amount)


def _patch_valid_filters(monkeypatch: pytest.MonkeyPatch, bars: pd.DataFrame) -> None:
    import core.intraday_strategies.donchian_breakout as donchian_mod

    monkeypatch.setattr(donchian_mod, "calc_atr", lambda *_args, **_kwargs: pd.Series(2.0, index=bars.index))
    monkeypatch.setattr(donchian_mod, "ema", lambda series, _window: pd.Series(series * 0.98, index=series.index))
    monkeypatch.setattr(donchian_mod, "rolling_vwap_24h", lambda df: pd.Series(df["close"] * 0.98, index=df.index))
    monkeypatch.setattr(donchian_mod, "has_minimum_reward_after_fees", lambda *_args, **_kwargs: True)


def _ctx(
    bars: pd.DataFrame,
    *,
    regime: str = FastRegimeName.BULL_TREND.value,
    diag=None,
    bar_index: int = 100,
    open_position=None,
    cooldown=None,
) -> StrategyContext:
    return StrategyContext(
        symbol="BTC/USD",
        bars_1m=bars,
        bars_5m=bars,
        fast_regime=regime,
        fee_assumptions=FeeAssumptions(),
        open_position=open_position,
        cooldown=cooldown,
        bar_index=bar_index,
        bar_timestamp=bars.index[-1],
        extra={"strategy_diagnostics": diag} if diag is not None else {},
    )


def test_donchian_channel_excludes_current_bar():
    bars = _bars()
    channel = donchian_channel(bars["high"], bars["low"], bars["close"], 10, use_close=True)

    assert channel["donchian_high"].iloc[-1] == pytest.approx(bars["close"].iloc[-11:-1].max())
    assert channel["donchian_high"].iloc[-1] < bars["close"].iloc[-1]


def test_emits_signal_on_valid_close_channel_breakout(monkeypatch: pytest.MonkeyPatch):
    bars = _bars()
    _patch_valid_filters(monkeypatch, bars)
    diag = _DiagnosticsStub()

    sig = DonchianBreakoutStrategy(_cfg()).evaluate(_ctx(bars, diag=diag))

    assert sig is not None
    assert sig.direction == Direction.LONG
    assert sig.strategy_name == "donchian_breakout"
    assert sig.metadata["intraday_strategy_id"] == "donchian_breakout"
    assert sig.metadata["breakout_level"] == pytest.approx(bars["close"].iloc[-49:-1].max())
    assert sig.metadata["lookback_bars"] == 48
    assert sig.metadata["atr"] == pytest.approx(2.0)
    assert sig.metadata["channel_width"] > 0.0
    assert metadata_complete(sig.metadata)
    assert sig.stop_loss == pytest.approx(103.0)
    assert sig.take_profit == pytest.approx(111.0)
    assert diag.counts[("donchian_breakout", "breakout_pass")] == 1
    assert diag.counts[("donchian_breakout", "signal_emitted")] == 1


def test_high_channel_mode_uses_prior_highs(monkeypatch: pytest.MonkeyPatch):
    bars = _bars()
    bars.iloc[-2, bars.columns.get_loc("high")] = 120.0
    _patch_valid_filters(monkeypatch, bars)

    assert DonchianBreakoutStrategy(_cfg(use_close_channel=True)).evaluate(_ctx(bars)) is not None
    assert DonchianBreakoutStrategy(_cfg(use_close_channel=False)).evaluate(_ctx(bars)) is None


def test_regime_filter_blocks_range_crab(monkeypatch: pytest.MonkeyPatch):
    bars = _bars()
    _patch_valid_filters(monkeypatch, bars)

    sig = DonchianBreakoutStrategy(_cfg()).evaluate(_ctx(bars, regime=FastRegimeName.RANGE_CRAB.value))

    assert sig is None


def test_trend_filter_blocks_below_vwap_and_ema(monkeypatch: pytest.MonkeyPatch):
    bars = _bars()
    _patch_valid_filters(monkeypatch, bars)
    import core.intraday_strategies.donchian_breakout as donchian_mod

    monkeypatch.setattr(donchian_mod, "ema", lambda series, _window: pd.Series(series * 1.02, index=series.index))
    monkeypatch.setattr(donchian_mod, "rolling_vwap_24h", lambda df: pd.Series(df["close"] * 1.02, index=df.index))

    sig = DonchianBreakoutStrategy(_cfg()).evaluate(_ctx(bars))

    assert sig is None


def test_atr_expansion_min_and_max_block(monkeypatch: pytest.MonkeyPatch):
    bars = _bars()
    _patch_valid_filters(monkeypatch, bars)
    import core.intraday_strategies.donchian_breakout as donchian_mod

    low_then_high_atr = pd.Series(np.r_[np.full(len(bars) - 1, 2.0), 0.5], index=bars.index)
    monkeypatch.setattr(donchian_mod, "calc_atr", lambda *_args, **_kwargs: low_then_high_atr)
    assert DonchianBreakoutStrategy(_cfg()).evaluate(_ctx(bars)) is None

    extreme_atr = pd.Series(np.r_[np.full(len(bars) - 1, 2.0), 10.0], index=bars.index)
    monkeypatch.setattr(donchian_mod, "calc_atr", lambda *_args, **_kwargs: extreme_atr)
    assert DonchianBreakoutStrategy(_cfg()).evaluate(_ctx(bars)) is None


def test_volume_filter_blocks_low_relative_volume(monkeypatch: pytest.MonkeyPatch):
    bars = _bars()
    bars.iloc[-1, bars.columns.get_loc("volume")] = 900.0
    _patch_valid_filters(monkeypatch, bars)

    sig = DonchianBreakoutStrategy(_cfg(volume_multiple=1.0)).evaluate(_ctx(bars))

    assert sig is None


def test_expected_edge_uses_take_profit_distance(monkeypatch: pytest.MonkeyPatch):
    bars = _bars()
    _patch_valid_filters(monkeypatch, bars)

    sig = DonchianBreakoutStrategy(_cfg()).evaluate(_ctx(bars))

    assert sig is not None
    assert sig.metadata["expected_edge_pct"] == pytest.approx((sig.take_profit - sig.entry_price) / sig.entry_price)


def test_fee_edge_rejection_is_diagnosed(monkeypatch: pytest.MonkeyPatch):
    bars = _bars()
    _patch_valid_filters(monkeypatch, bars)
    diag = _DiagnosticsStub()
    import core.intraday_strategies.donchian_breakout as donchian_mod

    monkeypatch.setattr(donchian_mod, "has_minimum_reward_after_fees", lambda *_args, **_kwargs: False)

    sig = DonchianBreakoutStrategy(_cfg()).evaluate(_ctx(bars, diag=diag))

    assert sig is None
    assert diag.counts[("donchian_breakout", "fee_edge_rejected")] == 1
    assert ("donchian_breakout", "fee_edge_pass") not in diag.counts


def test_open_position_and_cooldown_block(monkeypatch: pytest.MonkeyPatch):
    bars = _bars()
    _patch_valid_filters(monkeypatch, bars)
    diag = _DiagnosticsStub()
    open_position = OpenPositionState(
        strategy_id="donchian_breakout",
        symbol="BTC/USD",
        entry_price=100.0,
        qty=1.0,
        stop_loss=99.0,
    )
    cooldown = CooldownState(strategy_id="donchian_breakout", symbol="BTC/USD", bars_remaining=3)

    assert DonchianBreakoutStrategy(_cfg()).evaluate(_ctx(bars, diag=diag, open_position=open_position)) is None
    assert DonchianBreakoutStrategy(_cfg()).evaluate(_ctx(bars, diag=diag, cooldown=cooldown)) is None
    assert diag.counts[("donchian_breakout", "existing_position_blocked")] == 1
    assert diag.counts[("donchian_breakout", "cooldown_blocked")] == 1


def test_next_bar_hold_confirmation_waits_for_following_close(monkeypatch: pytest.MonkeyPatch):
    bars = _bars()
    _patch_valid_filters(monkeypatch, bars)
    strat = DonchianBreakoutStrategy(_cfg(confirmation_mode="next_bar_hold"))

    assert strat.evaluate(_ctx(bars, bar_index=100)) is None
    next_bars = pd.concat(
        [
            bars,
            pd.DataFrame(
                {
                    "open": [106.0],
                    "high": [107.0],
                    "low": [105.5],
                    "close": [106.5],
                    "volume": [1500.0],
                },
                index=[bars.index[-1] + pd.Timedelta(minutes=5)],
            ),
        ]
    )
    _patch_valid_filters(monkeypatch, next_bars)

    sig = strat.evaluate(_ctx(next_bars, bar_index=101))

    assert sig is not None
    assert sig.metadata["confirmation_mode"] == "next_bar_hold"


def test_retest_hold_confirmation_requires_retest(monkeypatch: pytest.MonkeyPatch):
    bars = _bars()
    _patch_valid_filters(monkeypatch, bars)
    strat = DonchianBreakoutStrategy(_cfg(confirmation_mode="retest_hold"))

    assert strat.evaluate(_ctx(bars, bar_index=100)) is None
    level = bars["close"].iloc[-49:-1].max()
    retest_bars = pd.concat(
        [
            bars,
            pd.DataFrame(
                {
                    "open": [106.0],
                    "high": [107.0],
                    "low": [level - 0.1],
                    "close": [level + 0.2],
                    "volume": [1500.0],
                },
                index=[bars.index[-1] + pd.Timedelta(minutes=5)],
            ),
        ]
    )
    _patch_valid_filters(monkeypatch, retest_bars)

    sig = strat.evaluate(_ctx(retest_bars, bar_index=101))

    assert sig is not None
    assert sig.metadata["confirmation_mode"] == "retest_hold"
