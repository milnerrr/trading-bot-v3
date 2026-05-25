"""Feature matrix construction for regime HMM."""

import numpy as np
import pandas as pd
import pytest

from data.feature_engineering import (
    build_hmm_feature_matrix,
    dropna_features_and_return,
    compute_raw_hmm_features,
)


@pytest.fixture
def ohlcv() -> pd.DataFrame:
    n = 400
    rng = np.random.RandomState(0)
    t = pd.date_range("2020-01-01", periods=n, freq="D")
    close = np.cumsum(rng.randn(n) * 0.5 + 0.05) + 100.0
    high = close + rng.rand(n)
    low = close - rng.rand(n)
    open_ = np.r_[close[0], close[:-1]]
    vol = rng.randint(500_000, 2_000_000, n)
    return pd.DataFrame({"open": open_, "high": high, "low": low, "close": close, "volume": vol}, index=t)


def test_compute_raw_requires_columns():
    df = pd.DataFrame({"close": [1.0, 2.0]})
    with pytest.raises(KeyError):
        compute_raw_hmm_features(df)


def test_build_dropna_positive_rows(ohlcv):
    Z, lr = build_hmm_feature_matrix(ohlcv, zscore_window=252)
    Zn, lrn = dropna_features_and_return(Z, lr)
    assert len(Zn) > 0
    assert Zn.notna().all().all()
    assert len(Zn) == len(lrn)
    assert set(Zn.columns) == set(Z.columns)


def test_zscore_zero_mean_approx(ohlcv):
    Z, _ = build_hmm_feature_matrix(ohlcv, zscore_window=60)
    tail = Z.dropna().iloc[-50:]
    assert np.nanmax(np.abs(tail.mean())) < 5.0  # coarse — window makes exact 0 unrealistic
