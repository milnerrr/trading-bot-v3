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
    orch = StrategyOrchestrator(infos, strategy_cfg=_breakout_cfg())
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
    orch = StrategyOrchestrator(infos, strategy_cfg=_breakout_cfg())
    rs = _regime_state(3, 0, p=0.3)  # below 0.55
    sym = "SPY"
    sigs = orch.generate_signals([sym], {sym: _bars()}, rs, is_flickering=False)
    assert len(sigs) == 1
    assert sigs[0].position_size_pct < 0.95
    assert sigs[0].leverage == 1.0
    assert "UNCERTAINTY" in sigs[0].reasoning


def test_stop_out_reentry_cooldown():
    # Default ``min_ohlcv_bars`` (55) exceeds the short slice below; use a tight warmup
    # so we still exercise re-entry cooldown bar counting.
    ind = replace(config.STRATEGY.indicators, min_ohlcv_bars=10, ema_window=10, atr_window=10)
    cfg = _breakout_cfg(replace(config.STRATEGY, indicators=ind))
    orch = _three_regime_orch(strategy_cfg=cfg)
    orch._cooldown_bars = 4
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
    sym = "SPY"
    bars = _bars(n=40)
    orch.record_stop_out(sym, bar_time=pd.Timestamp(bars.index[10]).to_pydatetime())

    df_short = bars.iloc[:14]
    sigs = orch.generate_signals([sym], {sym: df_short}, rs, is_flickering=False)
    assert len(sigs) == 1
    assert sigs[0].metadata.get("reentry_cooldown") is True
    assert sigs[0].position_size_pct == 0.0

    sigs2 = orch.generate_signals([sym], {sym: bars}, rs, is_flickering=False)
    assert sigs2[0].metadata.get("reentry_cooldown") is not True
    assert sigs2[0].position_size_pct > 0.0


def test_allocation_delta_exceeds_rebalance():
    assert allocation_delta_exceeds_rebalance(0.5, 0.7) is True
    assert allocation_delta_exceeds_rebalance(0.9, 0.95) is False


def _breakout_cfg(base=None):
    """Legacy breakout entry — tests that need a signal without constructing a dip pullback."""
    base = base if base is not None else config.STRATEGY
    return replace(base, entry_mode=replace(base.entry_mode, mode="breakout"))


def _three_regime_orch(strategy_cfg=None):
    infos = [
        RegimeInfo(0, "A", 0.0, 0.01),
        RegimeInfo(1, "B", 0.0, 0.02),
        RegimeInfo(2, "C", 0.0, 0.05),
    ]
    if strategy_cfg is None:
        strategy_cfg = _breakout_cfg()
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
    cfg = _breakout_cfg(
        replace(
            config.STRATEGY,
            leverage=replace(config.STRATEGY.leverage, allow_low_vol_leverage=True, low_vol_leverage=1.25),
        )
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
    cfg = _breakout_cfg(
        replace(
            config.STRATEGY,
            leverage=replace(
                config.STRATEGY.leverage,
                allow_low_vol_leverage=True,
                low_vol_leverage=1.25,
                leverage_min_confidence=0.75,
            ),
        )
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


# --- Regime allocation cap --------------------------------------------------
from core.regime_strategies import apply_regime_allocation_cap  # noqa: E402
from config import RegimeAllocationCapConfig  # noqa: E402


def _crypto_cap_cfg() -> RegimeAllocationCapConfig:
    return RegimeAllocationCapConfig(
        crash_cap=0.00,
        strong_bear_cap=0.00,
        bear_cap=0.10,
        weak_bear_cap=0.20,
        neutral_cap=0.30,
        weak_bull_cap=0.45,
        bull_cap=0.60,
        strong_bull_cap=0.70,
        euphoria_cap=0.40,
    )


def _equity_cap_cfg() -> RegimeAllocationCapConfig:
    """Mirror ``config.RegimeAllocationCapConfig`` equities defaults (bull-side uncapped)."""
    return RegimeAllocationCapConfig(
        crash_cap=0.00,
        strong_bear_cap=0.10,
        bear_cap=0.35,
        weak_bear_cap=0.50,
        neutral_cap=0.65,
        weak_bull_cap=None,
        bull_cap=None,
        strong_bull_cap=None,
        euphoria_cap=0.75,
    )


def test_apply_regime_allocation_cap_crypto_bear():
    capped, applied = apply_regime_allocation_cap(0.85, "BEAR", _crypto_cap_cfg())
    assert capped == pytest.approx(0.10)
    assert applied == pytest.approx(0.10)


def test_apply_regime_allocation_cap_crypto_strong_bear_to_zero():
    capped, applied = apply_regime_allocation_cap(0.40, "STRONG_BEAR", _crypto_cap_cfg())
    assert capped == pytest.approx(0.0)
    assert applied == pytest.approx(0.0)


def test_apply_regime_allocation_cap_crypto_crash_to_zero():
    capped, applied = apply_regime_allocation_cap(0.55, "CRASH", _crypto_cap_cfg())
    assert capped == pytest.approx(0.0)
    assert applied == pytest.approx(0.0)


def test_apply_regime_allocation_cap_crypto_neutral():
    # Target above cap → clamped to 0.30.
    capped, applied = apply_regime_allocation_cap(0.85, "NEUTRAL", _crypto_cap_cfg())
    assert capped == pytest.approx(0.30)
    assert applied == pytest.approx(0.30)


def test_apply_regime_allocation_cap_equities_bear():
    capped, applied = apply_regime_allocation_cap(0.85, "BEAR", _equity_cap_cfg())
    assert capped == pytest.approx(0.35)
    assert applied == pytest.approx(0.35)


def test_apply_regime_allocation_cap_below_cap_unchanged():
    # Strategy already below the cap → no change, no cap applied flag.
    capped, applied = apply_regime_allocation_cap(0.05, "BEAR", _crypto_cap_cfg())
    assert capped == pytest.approx(0.05)
    assert applied is None


def test_apply_regime_allocation_cap_zero_preserved():
    # Explicit exit (0.0) must never be raised by the cap.
    capped, applied = apply_regime_allocation_cap(0.0, "BEAR", _crypto_cap_cfg())
    assert capped == pytest.approx(0.0)
    assert applied is None


def test_apply_regime_allocation_cap_uncapped_label_passthrough():
    # Equities default leaves BULL uncapped — strategy ladder passes through unchanged.
    capped, applied = apply_regime_allocation_cap(0.95, "BULL", _equity_cap_cfg())
    assert capped == pytest.approx(0.95)
    assert applied is None


def test_apply_regime_allocation_cap_crypto_bull_capped():
    # Crypto preset caps BULL too.
    capped, applied = apply_regime_allocation_cap(0.95, "BULL", _crypto_cap_cfg())
    assert capped == pytest.approx(0.60)
    assert applied == pytest.approx(0.60)


def test_apply_regime_allocation_cap_crypto_strong_bull_capped():
    capped, applied = apply_regime_allocation_cap(0.95, "STRONG_BULL", _crypto_cap_cfg())
    assert capped == pytest.approx(0.70)
    assert applied == pytest.approx(0.70)


def test_apply_regime_allocation_cap_crypto_weak_bull_capped():
    capped, applied = apply_regime_allocation_cap(0.95, "WEAK_BULL", _crypto_cap_cfg())
    assert capped == pytest.approx(0.45)
    assert applied == pytest.approx(0.45)


def test_apply_regime_allocation_cap_crypto_euphoria_capped():
    capped, applied = apply_regime_allocation_cap(0.95, "EUPHORIA", _crypto_cap_cfg())
    assert capped == pytest.approx(0.40)
    assert applied == pytest.approx(0.40)


def test_apply_regime_allocation_cap_crypto_weak_bear_capped():
    capped, applied = apply_regime_allocation_cap(0.85, "WEAK_BEAR", _crypto_cap_cfg())
    assert capped == pytest.approx(0.20)
    assert applied == pytest.approx(0.20)


def test_crypto_cap_ladder_shape():
    """Crypto ladder: STRONG_BULL is the peak; EUPHORIA is detuned (cap pulled back to limit blow-off risk).
    Bull-side below STRONG_BULL and bear-side below NEUTRAL remain monotonically non-increasing.
    """
    cfg = _crypto_cap_cfg()
    # STRONG_BULL is the peak.
    assert cfg.strong_bull_cap >= cfg.bull_cap >= cfg.weak_bull_cap >= cfg.neutral_cap
    assert cfg.neutral_cap >= cfg.weak_bear_cap >= cfg.bear_cap >= cfg.strong_bear_cap >= cfg.crash_cap
    # EUPHORIA is explicitly capped below STRONG_BULL to detune blow-off exposure.
    assert cfg.euphoria_cap < cfg.strong_bull_cap


def test_orchestrator_caps_mid_vol_strategy_in_bear_crypto():
    """Path-level: MidVolCautiousStrategy proposing 0.85 in BEAR must be capped to 0.10 (crypto)."""
    cfg = replace(config.STRATEGY, regime_allocation_cap=_crypto_cap_cfg())
    infos = [
        RegimeInfo(0, "A", 0.0, 0.01),
        RegimeInfo(1, "B", 0.0, 0.02),
        RegimeInfo(2, "C", 0.0, 0.05),
    ]
    orch = StrategyOrchestrator(infos, strategy_cfg=cfg)
    # state_id=1 (mid-vol bucket); semantic label BEAR; high confidence to avoid uncertainty halving.
    rs = RegimeState(
        label="BEAR",
        state_id=1,
        probability=0.9,
        state_probabilities=np.array([0.05, 0.9, 0.05]),
        is_confirmed=True,
        consecutive_bars=5,
        uncertainty_size_multiplier=1.0,
        flickering=False,
    )
    sigs = orch.generate_signals(["BTCUSD"], {"BTCUSD": _bars()}, rs, is_flickering=False)
    assert len(sigs) == 1
    sig = sigs[0]
    assert sig.position_size_pct <= 0.10 + 1e-9
    assert sig.metadata.get("regime_allocation_cap_applied") == pytest.approx(0.10)


def test_orchestrator_caps_strong_bear_crypto_to_zero():
    """STRONG_BEAR in crypto caps allocation to 0 even when defensive overlay alone would allow up to crash_allocation."""
    cfg = replace(config.STRATEGY, regime_allocation_cap=_crypto_cap_cfg())
    infos = [
        RegimeInfo(0, "A", 0.0, 0.01),
        RegimeInfo(1, "B", 0.0, 0.02),
        RegimeInfo(2, "C", 0.0, 0.05),
    ]
    orch = StrategyOrchestrator(infos, strategy_cfg=cfg)
    rs = RegimeState(
        label="STRONG_BEAR",
        state_id=2,
        probability=0.9,
        state_probabilities=np.array([0.05, 0.05, 0.9]),
        is_confirmed=True,
        consecutive_bars=5,
        uncertainty_size_multiplier=1.0,
        flickering=False,
    )
    sigs = orch.generate_signals(["BTCUSD"], {"BTCUSD": _bars()}, rs, is_flickering=False)
    assert len(sigs) == 1
    assert sigs[0].position_size_pct == pytest.approx(0.0)


def test_orchestrator_bull_regime_not_reduced_by_equities_default():
    """Equities BULL has no default cap — strategy target must pass through unchanged."""
    cfg = _breakout_cfg(replace(config.STRATEGY, regime_allocation_cap=_equity_cap_cfg()))
    infos = [
        RegimeInfo(0, "A", 0.0, 0.01),
        RegimeInfo(1, "B", 0.0, 0.02),
        RegimeInfo(2, "C", 0.0, 0.05),
    ]
    orch = StrategyOrchestrator(infos, strategy_cfg=cfg)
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
    sig = sigs[0]
    # Default low_vol_allocation 0.95 → uncapped under equities defaults.
    assert sig.position_size_pct == pytest.approx(float(config.STRATEGY.allocation.low_vol_allocation))
    assert "regime_allocation_cap_applied" not in sig.metadata


def test_orchestrator_caps_bull_regime_crypto():
    """Crypto preset caps BULL too — strategy target 0.95 must clamp to 0.60."""
    cfg = _breakout_cfg(replace(config.STRATEGY, regime_allocation_cap=_crypto_cap_cfg()))
    infos = [
        RegimeInfo(0, "A", 0.0, 0.01),
        RegimeInfo(1, "B", 0.0, 0.02),
        RegimeInfo(2, "C", 0.0, 0.05),
    ]
    orch = StrategyOrchestrator(infos, strategy_cfg=cfg)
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
    sigs = orch.generate_signals(["BTCUSD"], {"BTCUSD": _bars()}, rs, is_flickering=False)
    assert len(sigs) == 1
    sig = sigs[0]
    assert sig.position_size_pct <= 0.60 + 1e-9
    assert sig.metadata.get("regime_allocation_cap_applied") == pytest.approx(0.60)


def test_crypto_preset_sets_crypto_caps(monkeypatch):
    """ASSET_MARKET=crypto reload must install the full crypto cap ladder in STRATEGY."""
    import importlib
    import config as cfg_mod
    monkeypatch.setenv("ASSET_MARKET", "crypto")
    importlib.reload(cfg_mod)
    try:
        cap = cfg_mod.STRATEGY.regime_allocation_cap
        assert cap.crash_cap == 0.00
        assert cap.strong_bear_cap == 0.00
        assert cap.bear_cap == 0.10
        assert cap.weak_bear_cap == 0.20
        assert cap.neutral_cap == 0.30
        assert cap.weak_bull_cap == 0.45
        assert cap.bull_cap == 0.60
        assert cap.strong_bull_cap == 0.70
        assert cap.euphoria_cap == 0.40
    finally:
        monkeypatch.setenv("ASSET_MARKET", "equities")
        importlib.reload(cfg_mod)


def test_crypto_preset_cap_ladder_shape(monkeypatch):
    """Reloaded crypto preset: STRONG_BULL is the peak; EUPHORIA is detuned below STRONG_BULL.
    All labels must be capped, and the non-EUPHORIA segment is monotonically non-increasing.
    """
    import importlib
    import config as cfg_mod
    monkeypatch.setenv("ASSET_MARKET", "crypto")
    importlib.reload(cfg_mod)
    try:
        cap = cfg_mod.STRATEGY.regime_allocation_cap
        ordered = [
            ("STRONG_BULL", cap.strong_bull_cap),
            ("BULL", cap.bull_cap),
            ("WEAK_BULL", cap.weak_bull_cap),
            ("NEUTRAL", cap.neutral_cap),
            ("WEAK_BEAR", cap.weak_bear_cap),
            ("BEAR", cap.bear_cap),
            ("STRONG_BEAR", cap.strong_bear_cap),
            ("CRASH", cap.crash_cap),
        ]
        for (hi_label, hi), (lo_label, lo) in zip(ordered, ordered[1:]):
            assert hi is not None, f"{hi_label} must be capped under crypto preset"
            assert lo is not None, f"{lo_label} must be capped under crypto preset"
            assert hi >= lo, f"{hi_label} ({hi}) must be >= {lo_label} ({lo})"
        assert cap.euphoria_cap is not None, "EUPHORIA must be capped under crypto preset"
        assert cap.euphoria_cap < cap.strong_bull_cap, (
            f"EUPHORIA ({cap.euphoria_cap}) must be detuned below STRONG_BULL ({cap.strong_bull_cap})"
        )
    finally:
        monkeypatch.setenv("ASSET_MARKET", "equities")
        importlib.reload(cfg_mod)
