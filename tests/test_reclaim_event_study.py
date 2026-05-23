"""Reclaim event study unit tests (synthetic bars, no Alpaca)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from research.event_study_common import attach_forward_outcomes, precompute_features, fast_regime_series
from research.reclaim_study import detect_reclaim_events, build_summary
from research.windows import tag_window


def _synth_btc_5m(n: int = 800, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2024-02-01", periods=n, freq="5min", tz="UTC")
    c = 50_000 + np.cumsum(rng.normal(0, 80, size=n))
    high = c + rng.uniform(10, 200, size=n)
    low = c - rng.uniform(10, 200, size=n)
    open_ = np.r_[c[0], c[:-1]]
    vol = rng.uniform(1e5, 2e5, size=n)
    df = pd.DataFrame(
        {"open": open_, "high": high, "low": low, "close": c, "volume": vol},
        index=idx,
    )
    feat = precompute_features(df)
    feat["fast_regime"] = fast_regime_series(feat)
    return feat


def test_tag_window_inside_q1():
    name, split = tag_window(pd.Timestamp("2024-02-15", tz="UTC"))
    assert name == "2024_q1"
    assert split == "development"


def test_detect_reclaim_events_nonempty():
    df = _synth_btc_5m(1200)
    events = detect_reclaim_events(df)
    assert not events.empty
    assert "event_type" in events.columns
    assert set(events["event_type"].unique()) & {"bb_lower_reclaim", "rsi_reclaim"}


def test_attach_forward_outcomes():
    df = _synth_btc_5m(600)
    events = detect_reclaim_events(df)
    events = events.head(50)
    out = attach_forward_outcomes(events, df)
    assert "fwd_ret_3" in out.columns
    assert out["fwd_ret_3"].notna().any()


def test_build_summary_columns():
    df = _synth_btc_5m(1500)
    events = detect_reclaim_events(df)
    study = attach_forward_outcomes(events, df)
    summary = build_summary(study)
    assert not summary.empty
    assert "sample_count" in summary.columns
    assert "hit_rate_above_0_45pct" in summary.columns
    assert "regime_breakdown" in summary.columns
