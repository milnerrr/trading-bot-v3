"""HMM training vs live inference timeframe (P0-1)."""

import config
import numpy as np
import pandas as pd

from data.feature_engineering import build_hmm_feature_matrix


def test_hmm_config_declares_daily_training_timeframe():
    assert str(config.HMM.training_timeframe).lower().find("day") >= 0


def test_naive_intraday_index_coerces_to_utc():
    """Live merge path must tolerate Alpaca-style tz-naive bar indices."""
    from main import _utc_datetime_index

    naive = pd.date_range("2024-01-02 14:00:00", periods=5, freq="5min")
    utc_idx = _utc_datetime_index(naive)
    assert str(utc_idx.tz) == "UTC"
    assert utc_idx[0].hour == 14


def test_utc_datetime_index_accepts_scalar_timestamp():
    """Single-bar day slice uses index[-1] (scalar); DatetimeIndex must not raise."""
    from datetime import timezone

    from main import _utc_datetime_index

    ts = pd.Timestamp("2026-05-14 02:34:00", tz=timezone.utc)
    out = _utc_datetime_index(ts)
    assert len(out) == 1
    assert out[0] == ts
    assert str(out.tz) == "UTC"


def test_daily_hist_row_drop_uses_scalar_tail_ts():
    """Merge path must compare normalized daily index to a scalar (not length-1 DTI)."""
    from datetime import timezone

    from main import _utc_datetime_index

    idx = pd.date_range("2026-05-12", periods=5, freq="D", tz=timezone.utc)
    hist = pd.DataFrame({"open": 1.0, "high": 2.0, "low": 0.5, "close": 1.5, "volume": 1e3}, index=idx)
    bar_ts = pd.Timestamp("2026-05-14 12:00:00", tz=timezone.utc)
    tail_ts = _utc_datetime_index(bar_ts).normalize()[0]
    filtered = hist[hist.index.normalize() != tail_ts]
    assert len(filtered) == len(idx) - 1
    assert tail_ts == bar_ts.normalize()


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
