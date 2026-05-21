"""Unit tests for VWAP MR and EMA momentum strategies."""

import numpy as np
import pandas as pd
import pytest

import config
from core.fast_regime import FastRegimeName
from core.intraday_orchestrator import IntradayOrchestrator
from core.intraday_strategies.context import FeeAssumptions, StrategyContext
from core.intraday_strategies.ema_momentum import EMAMomentumStrategy
from core.intraday_strategies.vwap_mr import VWAPMeanReversionStrategy
from core.regime_strategies import Direction, Signal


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


class _DiagnosticsStub:
    def __init__(self) -> None:
        self.counts = {}

    def inc(self, strategy_id: str, counter_name: str, amount: int = 1) -> None:
        key = (strategy_id, counter_name)
        self.counts[key] = int(self.counts.get(key, 0)) + int(amount)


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


def test_strategy_config_defaults_loaded():
    assert config.INTRADAY.vwap_mr.zscore_entry == pytest.approx(-2.0)
    assert config.INTRADAY.vwap_mr.tp_mode == "vwap"
    assert config.INTRADAY.ema_momentum.ema_fast == 9
    assert config.INTRADAY.ema_momentum.atr_tp_multiple == pytest.approx(1.0)
    assert config.INTRADAY.bb_keltner_squeeze.bb_period == 20
    assert config.INTRADAY.bb_keltner_squeeze.atr_tp_multiple == pytest.approx(2.0)
    assert config.INTRADAY.donchian_breakout.lookback_bars == 48
    assert config.INTRADAY.donchian_breakout.atr_tp_multiple == pytest.approx(2.5)


def test_vwap_mr_blocks_signal_when_tp_edge_below_fee_gate(monkeypatch: pytest.MonkeyPatch):
    from core.intraday_strategies import vwap_mr as vwap_mod

    bars = _trend_bars(120, up=False)
    bars.loc[bars.index[-2], "close"] = 50_010
    bars.loc[bars.index[-1], "close"] = 50_020

    monkeypatch.setattr(vwap_mod, "calc_atr", lambda *_args, **_kwargs: pd.Series(100.0, index=bars.index))
    monkeypatch.setattr(vwap_mod, "calc_adx", lambda *_args, **_kwargs: pd.Series(10.0, index=bars.index))
    monkeypatch.setattr(vwap_mod, "rolling_vwap_24h", lambda *_args, **_kwargs: bars["close"] + 50.0)
    monkeypatch.setattr(vwap_mod, "z_score", lambda *_args, **_kwargs: pd.Series(-2.5, index=bars.index))
    monkeypatch.setattr(vwap_mod, "has_minimum_reward_after_fees", lambda *_args, **_kwargs: False)

    strat = VWAPMeanReversionStrategy()
    ctx = StrategyContext(
        symbol="BTC/USD",
        bars_1m=bars,
        bars_5m=bars,
        fast_regime=FastRegimeName.RANGE_CRAB.value,
        fee_assumptions=FeeAssumptions(),
    )
    assert strat.evaluate(ctx) is None


def test_ema_momentum_blocks_signal_when_tp_edge_below_fee_gate(monkeypatch: pytest.MonkeyPatch):
    from core.intraday_strategies import ema_momentum as ema_mod

    bars = _trend_bars(150, up=True)
    bars.loc[bars.index[-6:-1], "volume"] = 1_000_000
    bars.loc[bars.index[-1], "volume"] = 2_500_000

    monkeypatch.setattr(ema_mod, "calc_atr", lambda *_args, **_kwargs: pd.Series(100.0, index=bars.index))
    monkeypatch.setattr(ema_mod, "calc_adx", lambda *_args, **_kwargs: pd.Series(35.0, index=bars.index))

    def _ema_stub(series: pd.Series, window: int) -> pd.Series:
        if window == 9:
            out = pd.Series(np.full(len(series), 100.0), index=series.index)
            out.iloc[-2] = 100.0
            out.iloc[-1] = 105.0
            return out
        if window == 21:
            out = pd.Series(np.full(len(series), 101.0), index=series.index)
            out.iloc[-2] = 102.0
            out.iloc[-1] = 104.0
            return out
        return pd.Series(np.full(len(series), 90.0), index=series.index)

    class _MacdStub:
        def __init__(self, close):
            self.close = close

        def macd_diff(self):
            return pd.Series(np.full(len(self.close), 1.0), index=self.close.index)

    monkeypatch.setattr(ema_mod, "ema", _ema_stub)
    monkeypatch.setattr(ema_mod, "MACD", _MacdStub)
    monkeypatch.setattr(ema_mod, "has_minimum_reward_after_fees", lambda *_args, **_kwargs: False)

    strat = EMAMomentumStrategy()
    ctx = StrategyContext(
        symbol="BTC/USD",
        bars_1m=bars,
        bars_5m=bars,
        bars_1h=bars.resample("1h").agg(
            {"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}
        ),
        fast_regime=FastRegimeName.BULL_TREND.value,
        fee_assumptions=FeeAssumptions(),
    )
    assert strat.evaluate(ctx) is None


def test_vwap_attribution_counters_increment(monkeypatch: pytest.MonkeyPatch):
    from core.intraday_strategies import vwap_mr as vwap_mod

    bars = _trend_bars(120, up=False)
    bars.loc[bars.index[-2], "close"] = 50_010
    bars.loc[bars.index[-1], "close"] = 50_020
    monkeypatch.setattr(vwap_mod, "calc_atr", lambda *_args, **_kwargs: pd.Series(100.0, index=bars.index))
    monkeypatch.setattr(vwap_mod, "calc_adx", lambda *_args, **_kwargs: pd.Series(10.0, index=bars.index))
    monkeypatch.setattr(vwap_mod, "rolling_vwap_24h", lambda *_args, **_kwargs: bars["close"] + 200.0)
    monkeypatch.setattr(vwap_mod, "z_score", lambda *_args, **_kwargs: pd.Series(-2.5, index=bars.index))
    monkeypatch.setattr(vwap_mod, "has_minimum_reward_after_fees", lambda *_args, **_kwargs: True)

    diag = _DiagnosticsStub()
    strat = VWAPMeanReversionStrategy()
    ctx = StrategyContext(
        symbol="BTC/USD",
        bars_1m=bars,
        bars_5m=bars,
        fast_regime=FastRegimeName.RANGE_CRAB.value,
        fee_assumptions=FeeAssumptions(),
        extra={"strategy_diagnostics": diag},
    )
    sig = strat.evaluate(ctx)
    assert sig is not None
    assert diag.counts.get(("vwap_mr", "bars_checked"), 0) == 1
    assert diag.counts.get(("vwap_mr", "signal_emitted"), 0) == 1


def test_ema_attribution_counters_increment(monkeypatch: pytest.MonkeyPatch):
    from core.intraday_strategies import ema_momentum as ema_mod

    bars = _trend_bars(150, up=True)
    bars.loc[bars.index[-6:-1], "volume"] = 1_000_000
    bars.loc[bars.index[-1], "volume"] = 2_500_000

    monkeypatch.setattr(ema_mod, "calc_atr", lambda *_args, **_kwargs: pd.Series(100.0, index=bars.index))
    monkeypatch.setattr(ema_mod, "calc_adx", lambda *_args, **_kwargs: pd.Series(35.0, index=bars.index))
    monkeypatch.setattr(ema_mod, "has_minimum_reward_after_fees", lambda *_args, **_kwargs: True)

    def _ema_stub(series: pd.Series, window: int) -> pd.Series:
        if window == 9:
            out = pd.Series(np.full(len(series), 100.0), index=series.index)
            out.iloc[-2] = 100.0
            out.iloc[-1] = 105.0
            return out
        if window == 21:
            out = pd.Series(np.full(len(series), 101.0), index=series.index)
            out.iloc[-2] = 102.0
            out.iloc[-1] = 104.0
            return out
        return pd.Series(np.full(len(series), 90.0), index=series.index)

    monkeypatch.setattr(ema_mod, "ema", _ema_stub)

    class _MacdStub:
        def __init__(self, close):
            self.close = close

        def macd_diff(self):
            return pd.Series(np.full(len(self.close), 1.0), index=self.close.index)

    monkeypatch.setattr(ema_mod, "MACD", _MacdStub)

    diag = _DiagnosticsStub()
    strat = EMAMomentumStrategy()
    ctx = StrategyContext(
        symbol="BTC/USD",
        bars_1m=bars,
        bars_5m=bars,
        bars_1h=bars.resample("1h").agg(
            {"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}
        ),
        fast_regime=FastRegimeName.BULL_TREND.value,
        fee_assumptions=FeeAssumptions(),
        extra={"strategy_diagnostics": diag},
    )
    sig = strat.evaluate(ctx)
    assert sig is not None
    assert diag.counts.get(("ema_momentum", "bars_checked"), 0) == 1
    assert diag.counts.get(("ema_momentum", "signal_emitted"), 0) == 1


def test_orchestrated_enabled_strategies_excludes_disabled_strategy(monkeypatch: pytest.MonkeyPatch):
    bars = _trend_bars(120, up=True)
    orch = IntradayOrchestrator(
        strategy_filter="orchestrated",
        enabled_strategies=["ema_momentum"],
    )

    class _State:
        class _R:
            value = FastRegimeName.BEAR_TREND.value

        active = _R()
        raw = _R()

    monkeypatch.setattr(orch.fast, "update", lambda *_args, **_kwargs: _State())

    def _signal(name: str) -> Signal:
        return Signal(
            symbol="BTC/USD",
            direction=Direction.LONG,
            confidence=0.8,
            entry_price=100.0,
            stop_loss=99.0,
            take_profit=101.0,
            position_size_pct=0.1,
            leverage=1.0,
            regime_id=0,
            regime_name="TEST",
            regime_probability=0.8,
            timestamp=pd.Timestamp("2026-01-01", tz="UTC").to_pydatetime(),
            reasoning=name,
            strategy_name=name,
            metadata={"intraday_strategy_id": name},
        )

    monkeypatch.setattr(orch._vwap, "evaluate", lambda *_args, **_kwargs: _signal("vwap_mr"))
    monkeypatch.setattr(orch._ema, "evaluate", lambda *_args, **_kwargs: _signal("ema_momentum"))
    out = orch.generate_signals("BTC/USD", bars)
    assert [s.strategy_name for s in out] == ["ema_momentum"]


def _intraday_test_signal(name: str, *, pct: float = 0.1) -> Signal:
    return Signal(
        symbol="BTC/USD",
        direction=Direction.LONG,
        confidence=0.8,
        entry_price=100.0,
        stop_loss=99.0,
        take_profit=101.0,
        position_size_pct=pct,
        leverage=1.0,
        regime_id=0,
        regime_name="TEST",
        regime_probability=0.8,
        timestamp=pd.Timestamp("2026-01-01", tz="UTC").to_pydatetime(),
        reasoning=name,
        strategy_name=name,
        metadata={"intraday_strategy_id": name},
    )


def _patch_fast_regime(monkeypatch: pytest.MonkeyPatch, orch: IntradayOrchestrator, regime: FastRegimeName) -> None:
    from types import SimpleNamespace

    state = SimpleNamespace(
        active=SimpleNamespace(value=regime.value),
        raw=SimpleNamespace(value=regime.value),
    )
    monkeypatch.setattr(orch.fast, "update", lambda *_args, **_kwargs: state)


def test_orchestrated_bull_regime_includes_bb_when_enabled(monkeypatch: pytest.MonkeyPatch):
    bars = _trend_bars(120, up=True)
    orch = IntradayOrchestrator(
        strategy_filter="orchestrated",
        enabled_strategies=["ema_momentum", "bb_squeeze"],
    )
    _patch_fast_regime(monkeypatch, orch, FastRegimeName.BULL_TREND)
    monkeypatch.setattr(orch._ema, "evaluate", lambda *_args, **_kwargs: _intraday_test_signal("ema_momentum"))
    monkeypatch.setattr(
        orch._bb,
        "evaluate",
        lambda *_args, **_kwargs: _intraday_test_signal("bb_keltner_squeeze"),
    )

    out = orch.generate_signals("BTC/USD", bars)

    assert [s.strategy_name for s in out] == ["ema_momentum", "bb_keltner_squeeze"]


def test_orchestrated_bull_regime_includes_donchian_when_enabled(monkeypatch: pytest.MonkeyPatch):
    bars = _trend_bars(120, up=True)
    orch = IntradayOrchestrator(
        strategy_filter="orchestrated",
        enabled_strategies=["donchian_breakout"],
    )
    _patch_fast_regime(monkeypatch, orch, FastRegimeName.BULL_TREND)
    monkeypatch.setattr(
        orch._donchian,
        "evaluate",
        lambda *_args, **_kwargs: _intraday_test_signal("donchian_breakout"),
    )

    out = orch.generate_signals("BTC/USD", bars)

    assert [s.strategy_name for s in out] == ["donchian_breakout"]


def test_orchestrated_volatile_regime_includes_bb_with_size_haircut(monkeypatch: pytest.MonkeyPatch):
    bars = _trend_bars(120, up=True)
    orch = IntradayOrchestrator(
        strategy_filter="orchestrated",
        enabled_strategies=["bb_squeeze"],
    )
    _patch_fast_regime(monkeypatch, orch, FastRegimeName.VOLATILE_TRANSITION)
    monkeypatch.setattr(
        orch._bb,
        "evaluate",
        lambda *_args, **_kwargs: _intraday_test_signal("bb_keltner_squeeze", pct=0.1),
    )

    out = orch.generate_signals("BTC/USD", bars)

    assert [s.strategy_name for s in out] == ["bb_keltner_squeeze"]
    assert out[0].position_size_pct == pytest.approx(0.05)
    assert out[0].metadata["orchestrator_size_multiplier"] == pytest.approx(0.5)


def test_orchestrated_volatile_regime_includes_donchian_with_size_haircut(monkeypatch: pytest.MonkeyPatch):
    bars = _trend_bars(120, up=True)
    orch = IntradayOrchestrator(
        strategy_filter="orchestrated",
        enabled_strategies=["donchian_breakout"],
    )
    _patch_fast_regime(monkeypatch, orch, FastRegimeName.VOLATILE_TRANSITION)
    monkeypatch.setattr(
        orch._donchian,
        "evaluate",
        lambda *_args, **_kwargs: _intraday_test_signal("donchian_breakout", pct=0.1),
    )

    out = orch.generate_signals("BTC/USD", bars)

    assert [s.strategy_name for s in out] == ["donchian_breakout"]
    assert out[0].position_size_pct == pytest.approx(0.05)
    assert out[0].metadata["orchestrator_size_multiplier"] == pytest.approx(0.5)


def test_orchestrated_range_crab_does_not_include_bb(monkeypatch: pytest.MonkeyPatch):
    bars = _trend_bars(120, up=True)
    orch = IntradayOrchestrator(
        strategy_filter="orchestrated",
        enabled_strategies=["vwap_mr", "bb_squeeze"],
    )
    _patch_fast_regime(monkeypatch, orch, FastRegimeName.RANGE_CRAB)
    monkeypatch.setattr(orch._vwap, "evaluate", lambda *_args, **_kwargs: _intraday_test_signal("vwap_mr"))
    monkeypatch.setattr(
        orch._bb,
        "evaluate",
        lambda *_args, **_kwargs: _intraday_test_signal("bb_keltner_squeeze"),
    )

    out = orch.generate_signals("BTC/USD", bars)

    assert [s.strategy_name for s in out] == ["vwap_mr"]


def test_orchestrated_range_crab_does_not_include_donchian(monkeypatch: pytest.MonkeyPatch):
    bars = _trend_bars(120, up=True)
    orch = IntradayOrchestrator(
        strategy_filter="orchestrated",
        enabled_strategies=["vwap_mr", "donchian_breakout"],
    )
    _patch_fast_regime(monkeypatch, orch, FastRegimeName.RANGE_CRAB)
    monkeypatch.setattr(orch._vwap, "evaluate", lambda *_args, **_kwargs: _intraday_test_signal("vwap_mr"))
    monkeypatch.setattr(
        orch._donchian,
        "evaluate",
        lambda *_args, **_kwargs: _intraday_test_signal("donchian_breakout"),
    )

    out = orch.generate_signals("BTC/USD", bars)

    assert [s.strategy_name for s in out] == ["vwap_mr"]


def test_enabled_strategies_bb_squeeze_isolates_bb(monkeypatch: pytest.MonkeyPatch):
    bars = _trend_bars(120, up=True)
    orch = IntradayOrchestrator(
        strategy_filter="orchestrated",
        enabled_strategies=["bb_squeeze"],
    )
    _patch_fast_regime(monkeypatch, orch, FastRegimeName.BULL_TREND)
    monkeypatch.setattr(orch._ema, "evaluate", lambda *_args, **_kwargs: _intraday_test_signal("ema_momentum"))
    monkeypatch.setattr(
        orch._bb,
        "evaluate",
        lambda *_args, **_kwargs: _intraday_test_signal("bb_keltner_squeeze"),
    )

    out = orch.generate_signals("BTC/USD", bars)

    assert [s.strategy_name for s in out] == ["bb_keltner_squeeze"]


def test_strategy_filter_donchian_returns_only_donchian(monkeypatch: pytest.MonkeyPatch):
    bars = _trend_bars(120, up=True)
    orch = IntradayOrchestrator(
        strategy_filter="donchian_breakout",
        enabled_strategies=[],
    )
    _patch_fast_regime(monkeypatch, orch, FastRegimeName.BULL_TREND)
    monkeypatch.setattr(orch._ema, "evaluate", lambda *_args, **_kwargs: _intraday_test_signal("ema_momentum"))
    monkeypatch.setattr(
        orch._donchian,
        "evaluate",
        lambda *_args, **_kwargs: _intraday_test_signal("donchian_breakout"),
    )

    out = orch.generate_signals("BTC/USD", bars)

    assert [s.strategy_name for s in out] == ["donchian_breakout"]
