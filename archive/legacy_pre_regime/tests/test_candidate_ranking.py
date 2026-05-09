"""Tests for candidate_ranking scoring and sizing helpers."""

import candidate_ranking as cr
import config


def test_conviction_tier_pct_max_slots_no_bonus():
    pct = cr.conviction_tier_pct(None, confidence=6, confluence_total_slots=6, sentiment_score=0.5)
    assert pct == min(config.MAX_POSITION_SIZE, config.POSITION_SIZE_CONFLUENCE_FULL)


def test_conviction_tier_pct_near_bonus():
    pct = cr.conviction_tier_pct(None, confidence=6, confluence_total_slots=6, sentiment_score=0.76)
    raw = config.POSITION_SIZE_CONFLUENCE_FULL + config.SENTIMENT_SIZE_BONUS_PCT
    expect = min(config.MAX_POSITION_SIZE, float(raw))
    assert pct == expect


def test_conviction_tier_pct_near_max_no_bonus():
    pct = cr.conviction_tier_pct(None, confidence=5, confluence_total_slots=6, sentiment_score=0.5)
    assert pct == min(config.MAX_POSITION_SIZE, config.POSITION_SIZE_CONFLUENCE_NEAR)


def test_conviction_tier_pct_below_tier_returns_none():
    assert (
        cr.conviction_tier_pct(None, confidence=4, confluence_total_slots=6, sentiment_score=0.9)
        is None
    )


def test_recalculate_tie_break_for_capital_changes_tie_usd():
    sig = {
        "direction": "long",
        "confidence": 5,
        "confluence_total_slots": 5,
        "atr": 2.0,
        "close": 100.0,
        "long_signals": {"a": True, "b": True, "c": True, "d": True, "e": True},
        "short_signals": {"a": False, "b": False, "c": False, "d": False, "e": False},
        "vol_avg20": 100.0,
        "volume": 100.0,
    }
    cand = cr.build_ranked_candidate("SYM", 0.5, sig)
    assert cand is not None
    a = cr.recalculate_tie_break_for_capital(cand, capital=500.0)
    b = cr.recalculate_tie_break_for_capital(cand, capital=2000.0)
    assert a.tie_break_reward_usd != b.tie_break_reward_usd


def test_pick_best_tie_break_reward():
    a = cr.RankedCandidate(
        symbol="AAA",
        sentiment=0.6,
        signal={"confidence": 5, "confluence_total_slots": 5},  # type: ignore[arg-type]
        composite_score=8.0,
        tie_break_reward_usd=10.0,
        position_size_pct=0.03,
    )
    b = cr.RankedCandidate(
        symbol="BBB",
        sentiment=0.6,
        signal={"confidence": 5, "confluence_total_slots": 5},  # type: ignore[arg-type]
        composite_score=8.0,
        tie_break_reward_usd=50.0,
        position_size_pct=0.05,
    )
    assert cr.pick_best([a, b]) is b
