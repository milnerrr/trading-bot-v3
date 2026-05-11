"""HMM training vs live inference timeframe (P0-1)."""

import config
import numpy as np
import pandas as pd

from data.feature_engineering import build_hmm_feature_matrix


def test_hmm_config_declares_daily_training_timeframe():
    assert str(config.HMM.training_timeframe).lower().find("day") >= 0


def test_feature_pipeline_used_for_daily_bars():
    idx = pd.date_range("2018-01-01", periods=400, freq="B", tz="UTC")
    w = np.arange(len(idx), dtype=float) * 0.01
    df = pd.DataFrame(
        {
            "open": 100 + w,
            "high": 101 + w,
            "low": 99 + w,
            "close": 100.5 + w,
            "volume": 1e6,
        },
        index=idx,
    )
    z, _ = build_hmm_feature_matrix(df)
    assert len(z) > 50
    med = z.index.to_series().diff().dt.total_seconds().median()
    assert med >= 60 * 60 * 20
