"""Regime strategy orchestration — vol rank vs label, rebalance band, uncertainty overlay."""

import numpy as np
import pandas as pd
import pytest

from core.regime_strategies import (
    Direction,
    HighVolDefensiveStrategy,
    LowVolBullStrategy,
    LABEL_TO_STRATEGY,
    MidVolCautiousStrategy,
    StrategyOrchestrator,
    allocation_delta_exceeds_rebalance,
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
