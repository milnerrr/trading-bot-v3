"""FastRegime classifier tests."""

import numpy as np
import pandas as pd

from core.fast_regime import FastRegimeClassifier, FastRegimeName, classify_raw_regime


def _bars(n: int, drift: float = 0.0, vol: float = 1.0) -> pd.DataFrame:
    idx = pd.date_range("2024-01-01", periods=n, freq="5min", tz="UTC")
    rng = np.random.default_rng(7)
    c = 100.0 + np.cumsum(rng.normal(drift, vol, size=n))
    return pd.DataFrame(
        {
            "open": c,
            "high": c + abs(vol),
            "low": c - abs(vol),
            "close": c,
            "volume": 1e6 + rng.uniform(0, 1e4, size=n),
        },
        index=idx,
    )


def test_insufficient_bars_returns_neutral():
    assert classify_raw_regime(_bars(10)) == FastRegimeName.NEUTRAL


def test_persistence_requires_three_bars():
    clf = FastRegimeClassifier()
    clf.cfg.persistence_bars = 3
    clf.cfg.min_bars = 30
    bars = _bars(80, drift=0.05, vol=0.3)
    s1 = clf.update(bars.iloc[:40])
    assert s1.active == FastRegimeName.NEUTRAL or s1.pending is not None
    for end in range(41, 81):
        clf.update(bars.iloc[:end])
    assert clf.state.active != FastRegimeName.NEUTRAL or clf.state.pending_count < 3
