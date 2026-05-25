"""Causal feature matrix: prefix slice last row matches full-matrix row (P2-6)."""

import numpy as np
import pandas as pd

from data.feature_engineering import build_hmm_feature_matrix, dropna_features_and_return


def test_incremental_daily_features_match_full_history_tail():
    idx = pd.date_range("2015-01-01", periods=500, freq="B", tz="UTC")
    rng = np.random.default_rng(42)
    c = 100 + np.cumsum(rng.normal(0, 0.4, size=len(idx)))
    df = pd.DataFrame(
        {
            "open": c,
            "high": c + 0.5,
            "low": c - 0.5,
            "close": c,
            "volume": 1e6 + rng.normal(0, 1e3, size=len(idx)),
        },
        index=idx,
    )
    full_z, lr = build_hmm_feature_matrix(df, zscore_window=120)
    full_c, _ = dropna_features_and_return(full_z, lr)
    if len(full_c) < 80:
        return
    for t in (200, 250, 300):
        prefix = df.iloc[: t + 1]
        pz, plr = build_hmm_feature_matrix(prefix, zscore_window=120)
        pc, _ = dropna_features_and_return(pz, plr)
        if pc.empty:
            continue
        ts = pc.index[-1]
        if ts not in full_c.index:
            continue
        a = pc.iloc[-1].to_numpy(dtype=float)
        b = full_c.loc[ts].to_numpy(dtype=float)
        assert np.allclose(a, b, equal_nan=True, rtol=1e-5, atol=1e-5)
