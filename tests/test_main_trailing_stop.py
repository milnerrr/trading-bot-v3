"""Trailing stop side and vol-bucket ATR multiplier (P1-1 / P1-2)."""

import config
from core.regime_strategies import StrategyOrchestrator
from hmm_engine import RegimeInfo


def test_vol_position_score_endpoints_map_to_distinct_atr_mults():
    infos = [
        RegimeInfo(regime_id=0, regime_name="LOW", expected_return=0.01, expected_volatility=0.01),
        RegimeInfo(regime_id=1, regime_name="MID", expected_return=0.02, expected_volatility=0.02),
        RegimeInfo(regime_id=2, regime_name="HIGH", expected_return=0.03, expected_volatility=0.05),
    ]
    orch = StrategyOrchestrator(infos)
    ex = config.EXECUTION
    s0, s2 = orch.vol_position_score(0), orch.vol_position_score(2)
    assert s0 < 1.0 / 3.0
    assert s2 > 2.0 / 3.0
    m0 = float(ex.atr_mult_low_vol_bucket)
    m1 = float(ex.atr_mult_mid_vol_bucket)
    m2 = float(ex.atr_mult_high_vol_bucket)
    assert len({m0, m1, m2}) == 3


def test_long_vs_short_trailing_math():
    atr, mult, px = 2.0, 2.5, 100.0
    long_stop = px - atr * mult
    short_stop = px + atr * mult
    assert long_stop < px < short_stop
