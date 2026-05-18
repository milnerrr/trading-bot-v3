"""Intraday metadata contract tests."""

from core.intraday_strategies.metadata import (
    build_intraday_metadata,
    metadata_complete,
    merge_intraday_metadata,
)


def test_build_intraday_metadata_has_required_keys():
    m = build_intraday_metadata(
        intraday_strategy_id="vwap_mr",
        fast_regime="RangeCrab",
        hmm_state="NEUTRAL",
    )
    assert metadata_complete(m)


def test_merge_preserves_extra():
    m = merge_intraday_metadata(
        {"custom": 1},
        intraday_strategy_id="ema_momentum",
        fast_regime="BullTrend",
    )
    assert m["custom"] == 1
    assert metadata_complete(m)
