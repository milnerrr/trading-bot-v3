"""Regime strategy orchestration — vol rank vs label, rebalance band, uncertainty overlay."""

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

import config
from core.regime_strategies import (
    DEFENSIVE_LABELS,
    Direction,
    HighVolDefensiveStrategy,
    LowVolBullStrategy,
    LABEL_TO_STRATEGY,
    MidVolCautiousStrategy,
    StrategyOrchestrator,
    allocation_delta_exceeds_rebalance,
    detect_shock,
)
from hmm_engine import RegimeInfo, RegimeState


def _bars(n: int = 60) -> pd.DataFrame:
    rng = np.random.RandomState(1)
    t = pd.date_range("2022-01-01", periods=n, freq="D")
    c = 100 + np.cumsum(rng.randn(n) * 0.3)
    h, low = c + 0.5, c - 0.5
    o = np.r_[c[0], c[:-1]]
    v = rng.randint(1_000_000, 2_000_000, n)
    return pd.DataFrame({"open": o, "high": h, "low": low, "close": c, "volume": v}, index=t)


def _regime_state(n_reg: int, state_id: int, p: float = 0.7) -> RegimeState:
    probs = np.zeros(n_reg, dtype=float)
    probs[state_id] = p
    rest = (1.0 - p) / max(n_reg - 1, 1)
    for i in range(n_reg):
        if i != state_id:
            probs[i] = rest
    return RegimeState(
        label="X",
        state_id=state_id,
        probability=float(p),
        state_probabilities=probs,
        is_confirmed=True,
        consecutive_bars=1,
        uncertainty_size_multiplier=1.0,
        flickering=False,
    )


def test_orchestrator_vol_rank_mapping_3_regimes():
    # Low / mid / high vol by expected_volatility
    infos = [
        RegimeInfo(0, "A", 0.0, 0.01),
        RegimeInfo(1, "B", 0.0, 0.02),
        RegimeInfo(2, "C", 0.0, 0.05),
    ]
    orch = StrategyOrchestrator(infos)
    assert isinstance(orch.strategy_for_regime(0), LowVolBullStrategy)
    assert isinstance(orch.strategy_for_regime(1), MidVolCautiousStrategy)
    assert isinstance(orch.strategy_for_regime(2), HighVolDefensiveStrategy)
    assert pytest.approx(orch.vol_position_score(0)) == 0.0
    assert pytest.approx(orch.vol_position_score(2)) == 1.0


def test_orchestrator_vol_rank_low_breakpoint_widens_low_bucket():
    """Raising low_vol_rank_max maps the middle regime to low-vol strategy (config wiring)."""
    infos = [
        RegimeInfo(0, "A", 0.0, 0.01),
        RegimeInfo(1, "B", 0.0, 0.02),
        RegimeInfo(2, "C", 0.0, 0.05),
    ]
    rr = config.STRATEGY.regime_routing
    cfg = replace(config.STRATEGY, regime_routing=replace(rr, low_vol_rank_max=0.5))
    orch = StrategyOrchestrator(infos, strategy_cfg=cfg)
    assert isinstance(orch.strategy_for_regime(0), LowVolBullStrategy)
    assert isinstance(orch.strategy_for_regime(1), LowVolBullStrategy)
    assert isinstance(orch.strategy_for_regime(2), HighVolDefensiveStrategy)


def test_label_to_strategy_covers_regime_names():
    for name, cls in LABEL_TO_STRATEGY.items():
        assert name
        assert cls in (LowVolBullStrategy, MidVolCautiousStrategy, HighVolDefensiveStrategy)


def test_rebalance_skip_flattens():
    infos = [
        RegimeInfo(0, "A", 0.0, 0.01),
        RegimeInfo(1, "B", 0.0, 0.02),
        RegimeInfo(2, "C", 0.0, 0.05),
    ]
    orch = StrategyOrchestrator(infos)
    rs = _regime_state(3, 0, p=0.8)
    sym = "SPY"
    sigs = orch.generate_signals(
        [sym],
        {sym: _bars()},
        rs,
        is_flickering=False,
        current_allocations_pct={sym: 0.95},
    )
    assert len(sigs) == 1
    assert sigs[0].direction == Direction.FLAT
    assert "rebalance skipped" in sigs[0].reasoning.lower()


def test_uncertainty_halves():
    infos = [
        RegimeInfo(0, "A", 0.0, 0.01),
        RegimeInfo(1, "B", 0.0, 0.02),
        RegimeInfo(2, "C", 0.0, 0.05),
    ]
    orch = StrategyOrchestrator(infos)
    rs = _regime_state(3, 0, p=0.3)  # below 0.55
    sym = "SPY"
    sigs = orch.generate_signals([sym], {sym: _bars()}, rs, is_flickering=False)
    assert len(sigs) == 1
    assert sigs[0].position_size_pct < 0.95
    assert sigs[0].leverage == 1.0
    assert "UNCERTAINTY" in sigs[0].reasoning


def test_allocation_delta_exceeds_rebalance():
    assert allocation_delta_exceeds_rebalance(0.5, 0.7) is True
    assert allocation_delta_exceeds_rebalance(0.9, 0.95) is False


def _three_regime_orch(strategy_cfg=None):
    infos = [
        RegimeInfo(0, "A", 0.0, 0.01),
        RegimeInfo(1, "B", 0.0, 0.02),
        RegimeInfo(2, "C", 0.0, 0.05),
    ]
    return StrategyOrchestrator(infos, strategy_cfg=strategy_cfg)


def test_default_allocations_do_not_exceed_one():
    """Defaults must produce no >1x exposure (allocation*leverage)."""
    s = config.STRATEGY
    a = s.allocation
    lev = s.leverage
    for alloc_name in (
        "low_vol_allocation",
        "mid_vol_allocation_trend",
        "mid_vol_allocation_no_trend",
        "high_vol_allocation",
        "crash_allocation",
    ):
        assert getattr(a, alloc_name) <= 1.0
    assert lev.low_vol_leverage * a.low_vol_allocation <= 1.0
    assert lev.allow_low_vol_leverage is False


def test_low_vol_strategy_no_default_leverage():
    """LowVolBullStrategy must not produce >1x by default."""
    orch = _three_regime_orch()
    rs = _regime_state(3, 0, p=0.95)  # high confidence
    rs = RegimeState(
        label="BULL",
        state_id=0,
        probability=rs.probability,
        state_probabilities=rs.state_probabilities,
        is_confirmed=True,
        consecutive_bars=10,
        uncertainty_size_multiplier=1.0,
        flickering=False,
    )
    sigs = orch.generate_signals(["SPY"], {"SPY": _bars()}, rs, is_flickering=False)
    assert len(sigs) == 1
    assert sigs[0].leverage == 1.0
    assert sigs[0].position_size_pct * sigs[0].leverage <= 1.0


def test_low_vol_leverage_only_when_explicitly_enabled():
    """With allow_low_vol_leverage=True and high confidence, leverage may exceed 1."""
    cfg = replace(
        config.STRATEGY,
        leverage=replace(config.STRATEGY.leverage, allow_low_vol_leverage=True, low_vol_leverage=1.25),
    )
    orch = _three_regime_orch(strategy_cfg=cfg)
    rs = RegimeState(
        label="BULL",
        state_id=0,
        probability=0.95,
        state_probabilities=np.array([0.95, 0.025, 0.025]),
        is_confirmed=True,
        consecutive_bars=10,
        uncertainty_size_multiplier=1.0,
        flickering=False,
    )
    sigs = orch.generate_signals(["SPY"], {"SPY": _bars()}, rs, is_flickering=False)
    assert len(sigs) == 1
    assert sigs[0].leverage == pytest.approx(1.25)


def test_low_vol_leverage_blocked_by_low_confidence():
    """Even with allow_low_vol_leverage=True, low confidence keeps leverage at 1.0."""
    cfg = replace(
        config.STRATEGY,
        leverage=replace(
            config.STRATEGY.leverage,
            allow_low_vol_leverage=True,
            low_vol_leverage=1.25,
            leverage_min_confidence=0.75,
        ),
    )
    orch = _three_regime_orch(strategy_cfg=cfg)
    rs = _regime_state(3, 0, p=0.60)  # below 0.75
    sigs = orch.generate_signals(["SPY"], {"SPY": _bars()}, rs, is_flickering=False)
    assert len(sigs) == 1
    assert sigs[0].leverage == 1.0


def _bars_with_crash(n: int = 60, drop_pct: float = -0.06) -> pd.DataFrame:
    """Bars where the last close drops by ``drop_pct`` from previous close."""
    df = _bars(n)
    last_close = float(df["close"].iloc[-2]) * (1.0 + drop_pct)
    df.loc[df.index[-1], "close"] = last_close
    df.loc[df.index[-1], "low"] = last_close - 0.5
    df.loc[df.index[-1], "high"] = float(df["close"].iloc[-2]) + 0.5
    return df


def test_detect_shock_negative_return():
    s = detect_shock(_bars_with_crash(drop_pct=-0.05), config.STRATEGY)
    assert s["triggered"] is True
    assert s["neg_return"] is True


def test_detect_shock_calm_bars_no_trigger():
    s = detect_shock(_bars(), config.STRATEGY)
    assert s["triggered"] is False


def test_shock_overlay_caps_low_vol_position():
    orch = _three_regime_orch()
    rs = _regime_state(3, 0, p=0.95)
    sigs = orch.generate_signals(
        ["SPY"], {"SPY": _bars_with_crash(drop_pct=-0.05)}, rs, is_flickering=False
    )
    assert len(sigs) == 1
    sig = sigs[0]
    cap = float(config.STRATEGY.shock.shock_defensive_cap)
    # Allow for tiny float drift after uncertainty multiplier composition.
    assert sig.position_size_pct <= cap + 1e-9
    assert sig.leverage == 1.0
    assert sig.metadata.get("shock_cap_applied") is True


def test_strategy_for_state_uses_label_for_crash():
    """CRASH/STRONG_BEAR labels must route to defensive strategy regardless of vol rank."""
    # Build a case where regime_id=0 is the LOW vol regime, but label says CRASH.
    orch = _three_regime_orch()
    rs = RegimeState(
        label="CRASH",
        state_id=0,
        probability=0.9,
        state_probabilities=np.array([0.9, 0.05, 0.05]),
        is_confirmed=True,
        consecutive_bars=3,
        uncertainty_size_multiplier=1.0,
        flickering=False,
    )
    strat = orch.strategy_for_state(rs)
    assert isinstance(strat, HighVolDefensiveStrategy)


def test_crash_label_caps_allocation():
    orch = _three_regime_orch()
    rs = RegimeState(
        label="CRASH",
        state_id=2,  # high-vol bucket already
        probability=0.9,
        state_probabilities=np.array([0.05, 0.05, 0.9]),
        is_confirmed=True,
        consecutive_bars=3,
        uncertainty_size_multiplier=1.0,
        flickering=False,
    )
    sigs = orch.generate_signals(["SPY"], {"SPY": _bars()}, rs, is_flickering=False)
    assert len(sigs) == 1
    sig = sigs[0]
    crash_cap = float(config.STRATEGY.allocation.crash_allocation)
    assert sig.position_size_pct <= crash_cap + 1e-9
    assert sig.leverage == 1.0


def test_defensive_labels_set():
    assert "CRASH" in DEFENSIVE_LABELS
    assert "STRONG_BEAR" in DEFENSIVE_LABELS
