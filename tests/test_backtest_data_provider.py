"""Tests for BacktestDataProvider parquet loading and access rules."""

from __future__ import annotations

from datetime import date

import pandas as pd
import pytest

from src.backtest.backtest_data_provider import BacktestDataProvider


pytest.importorskip("pyarrow")


def _build_session_minutes(session_date: str, start_price: float = 500.0) -> pd.DataFrame:
    ts_et = pd.date_range(f"{session_date} 09:30", f"{session_date} 15:59", freq="1min", tz="America/New_York")
    base = pd.Series(range(len(ts_et)), dtype="float64")
    close = start_price + base * 0.01
    frame = pd.DataFrame(
        {
            "timestamp_et": ts_et,
            "timestamp_utc": ts_et.tz_convert("UTC"),
            "symbol": "SPY",
            "open": close,
            "high": close + 0.05,
            "low": close - 0.05,
            "close": close,
            "volume": 1000,
            "trade_count": 100,
            "vwap": close,
        }
    )
    return frame


def _build_test_files(tmp_path, minute_df: pd.DataFrame, daily_df: pd.DataFrame, vix_df: pd.DataFrame) -> dict:
    minute_path = tmp_path / "spy_1min.parquet"
    daily_path = tmp_path / "spy_daily.parquet"
    vix_path = tmp_path / "vix_daily.parquet"
    minute_df.to_parquet(minute_path, index=False)
    daily_df.to_parquet(daily_path, index=False)
    vix_df.to_parquet(vix_path, index=False)
    return {
        "data": {
            "minute_bar_path": str(minute_path),
            "daily_bar_path": str(daily_path),
            "vix_daily_path": str(vix_path),
            "include_extended_hours": False,
        }
    }


@pytest.fixture
def fixture_data(tmp_path):
    minute_df = pd.concat(
        [
            _build_session_minutes("2024-01-02", 500.0),
            _build_session_minutes("2024-01-03", 505.0),
        ],
        ignore_index=True,
    )
    daily_df = pd.DataFrame(
        {
            "date": pd.to_datetime(["2023-12-29", "2024-01-02", "2024-01-03"]).date,
            "symbol": ["SPY", "SPY", "SPY"],
            "open": [498.0, 500.0, 505.0],
            "high": [501.0, 507.0, 510.0],
            "low": [495.0, 497.0, 503.0],
            "close": [500.0, 506.0, 508.0],
            "volume": [1_000_000, 1_100_000, 1_200_000],
        }
    )
    vix_df = pd.DataFrame(
        {
            "date": pd.to_datetime(["2023-12-29", "2024-01-02", "2024-01-03"]).date,
            "open": [14.0, 15.0, 16.0],
            "high": [15.0, 16.0, 17.0],
            "low": [13.0, 14.0, 15.0],
            "close": [14.5, 15.5, 16.5],
            "vix_regime": ["NORMAL", "NORMAL", "NORMAL"],
        }
    )
    config = _build_test_files(tmp_path, minute_df, daily_df, vix_df)
    return minute_df, daily_df, vix_df, config


def test_loads_synthetic_parquet_data(fixture_data):
    _, _, _, config = fixture_data
    provider = BacktestDataProvider(config)
    provider.load_data()
    session_bars = provider.get_session_bars(date(2024, 1, 2))
    assert len(session_bars) == 390
    assert provider.get_today_open(date(2024, 1, 2)) > 0
    assert provider.get_previous_close(date(2024, 1, 3)) > 0
    assert provider.get_vix_for_date(date(2024, 1, 3)) > 0


def test_rejects_duplicate_timestamps(fixture_data, tmp_path):
    minute_df, daily_df, vix_df, _ = fixture_data
    duplicate = pd.concat([minute_df, minute_df.iloc[[0]]], ignore_index=True)
    config = _build_test_files(tmp_path, duplicate, daily_df, vix_df)
    provider = BacktestDataProvider(config)
    with pytest.raises(ValueError, match="Duplicate minute timestamps"):
        provider.load_data()


def test_rejects_negative_prices(fixture_data, tmp_path):
    minute_df, daily_df, vix_df, _ = fixture_data
    minute_df = minute_df.copy()
    minute_df.loc[0, "close"] = -1.0
    config = _build_test_files(tmp_path, minute_df, daily_df, vix_df)
    provider = BacktestDataProvider(config)
    with pytest.raises(ValueError, match="non-positive values"):
        provider.load_data()


def test_get_daily_bars_before_excludes_current_session(fixture_data):
    _, _, _, config = fixture_data
    provider = BacktestDataProvider(config)
    provider.load_data()
    daily = provider.get_daily_bars_before(date(2024, 1, 3), lookback_days=10)
    assert date(2024, 1, 3) not in set(daily["date"])
    assert date(2024, 1, 2) in set(daily["date"])


def test_get_session_bars_returns_regular_session_only(fixture_data):
    _, _, _, config = fixture_data
    provider = BacktestDataProvider(config)
    provider.load_data()
    bars = provider.get_session_bars(date(2024, 1, 2))
    assert bars["timestamp_et"].dt.time.min().isoformat() == "09:30:00"
    assert bars["timestamp_et"].dt.time.max().isoformat() == "15:59:00"


def test_missing_minute_bars_are_reported(fixture_data, tmp_path):
    minute_df, daily_df, vix_df, _ = fixture_data
    reduced = minute_df.loc[minute_df.index != 50].copy()
    config = _build_test_files(tmp_path, reduced, daily_df, vix_df)
    provider = BacktestDataProvider(config)
    with pytest.warns(RuntimeWarning, match="Missing"):
        provider.load_data()
