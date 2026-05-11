"""Feature shape sanity for HMM inputs (P1-5)."""

import numpy as np
import pandas as pd

from data.feature_engineering import compute_raw_hmm_features, compute_raw_hmm_features_gaussian_subset


def test_gaussian_subset_is_narrower_than_full():
    idx = pd.date_range("2019-01-01", periods=300, freq="B", tz="UTC")
    rng = np.random.default_rng(1)
    c = 100 + np.cumsum(rng.normal(0, 0.5, size=len(idx)))
    df = pd.DataFrame(
        {"open": c, "high": c + 1, "low": c - 1, "close": c, "volume": np.abs(rng.normal(1e6, 1e5, size=len(idx)))},
        index=idx,
    )
    full = compute_raw_hmm_features(df)
    sub = compute_raw_hmm_features_gaussian_subset(df)
    assert sub.shape[1] < full.shape[1]
    assert "rsi_14" not in sub.columns
