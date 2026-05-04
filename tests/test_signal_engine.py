"""Tests for signal_engine.py — confluence logic with mock data."""

import numpy as np
import pandas as pd
import pytest
from unittest.mock import patch

import config
from signal_engine import SignalEngine


@pytest.fixture
def engine():
    """Create a SignalEngine with mocked Alpaca data client."""
    with patch("signal_engine.StockHistoricalDataClient"):
        yield SignalEngine()


def _make_bars(n: int = 50, base_price: float = 100.0, trend: str = "up") -> pd.DataFrame:
    """Generate synthetic 5-min OHLCV bars for testing."""
    np.random.seed(42)
    timestamps = pd.date_range("2026-01-02 09:30", periods=n, freq="5min")
    prices = []
    p = base_price
    for i in range(n):
        if trend == "up":
            p += np.random.uniform(0.0, 0.5)
        elif trend == "down":
            p -= np.random.uniform(0.0, 0.5)
        else:
            p += np.random.uniform(-0.3, 0.3)
        prices.append(p)

    df = pd.DataFrame({
        "timestamp": timestamps,
        "open": [p - np.random.uniform(0, 0.3) for p in prices],
        "high": [p + np.random.uniform(0.1, 0.5) for p in prices],
        "low": [p - np.random.uniform(0.1, 0.5) for p in prices],
        "close": prices,
        "volume": [float(np.random.uniform(50000, 200000)) for _ in range(n)],
    })
    # VWAP requires an ordered DatetimeIndex
    df.index = timestamps
    return df


def test_calculate_indicators(engine):
    """Indicators should be added to the dataframe."""
    df = _make_bars(50)
    result = engine.calculate_indicators(df)
    assert "vwap" in result.columns
    assert "ema9" in result.columns
    assert "ema21" in result.columns
    assert f"ema{config.TREND_FILTER_EMA}" in result.columns
    assert "rsi" in result.columns
    assert "atr" in result.columns
    assert "vol_avg20" in result.columns
    # Last row should have non-NaN values for most indicators
    last = result.iloc[-1]
    assert pd.notna(last["ema9"])
    assert pd.notna(last["rsi"])


def test_evaluate_signals_long(engine):
    """Strong uptrend with high sentiment should produce a long signal."""
    df = _make_bars(60, base_price=100.0, trend="up")
    # Force high volume on last bar to trigger volume signal
    df.loc[df.index[-1], "volume"] = df["volume"].mean() * 3
    signal = engine.evaluate_signals(df, sentiment_score=0.8)
    assert signal is not None
    assert signal["close"] > 0
    assert "long_signals" in signal
    assert "short_signals" in signal


def test_evaluate_signals_short(engine):
    """Strong downtrend with low sentiment should produce a short signal."""
    df = _make_bars(60, base_price=200.0, trend="down")
    df.loc[df.index[-1], "volume"] = df["volume"].mean() * 3
    signal = engine.evaluate_signals(df, sentiment_score=0.2)
    assert signal is not None
    assert "short_signals" in signal


def test_evaluate_signals_no_data(engine):
    """Should return None for insufficient data."""
    df = _make_bars(5)
    signal = engine.evaluate_signals(df, sentiment_score=0.5)
    assert signal is None


def test_evaluate_signals_none_df(engine):
    """Should return None for None dataframe."""
    assert engine.evaluate_signals(None, sentiment_score=0.5) is None


def test_signal_has_required_keys(engine):
    """Signal dict should have all required keys."""
    df = _make_bars(60)
    signal = engine.evaluate_signals(df, sentiment_score=0.5)
    assert signal is not None
    required_keys = [
        "direction", "confidence", "close", "vwap", "ema9", "ema21",
        f"ema{config.TREND_FILTER_EMA}",
        "trend_filter_blocked",
        "rsi", "volume", "vol_avg20", "atr", "sentiment",
        "adx", "confluence_total_slots", "confluence_required",
        "long_signals", "short_signals",
    ]
    for key in required_keys:
        assert key in signal, f"Missing key: {key}"


def test_confluence_threshold(engine, monkeypatch):
    """Verify evaluate_signals uses per-ticker signal_confluence."""
    df = _make_bars(60, base_price=100.0, trend="up")
    df.loc[df.index[-1], "volume"] = df["volume"].mean() * 3

    baseline = engine.evaluate_signals(df, sentiment_score=0.8)
    assert baseline is not None

    # Impossible to score 6/6 when ADX can never pass (threshold @ 999).
    monkeypatch.setitem(
        config.TICKER_CONFIG,
        "TEST",
        {"use_talib": True, "signal_confluence": 6, "adx_min": 999.0},
    )
    stricter = engine.evaluate_signals(df, sentiment_score=0.8, symbol="TEST")
    assert stricter is not None
    assert stricter["direction"] is None


def test_use_sentiment_false_omits_sentiment_slot(engine, monkeypatch):
    """When USE_SENTIMENT is false, sentiment is not a confluence check."""
    monkeypatch.setattr(config, "USE_SENTIMENT", False)
    monkeypatch.setitem(
        config.TICKER_CONFIG,
        "TEST",
        {"use_talib": False, "signal_confluence": 3},
    )
    df = _make_bars(60, base_price=100.0, trend="up")
    df.loc[df.index[-1], "volume"] = df["volume"].mean() * 3
    # Deliberately neutral score that would fail the sentiment gate if enabled
    signal = engine.evaluate_signals(df, sentiment_score=0.5, symbol="TEST")
    assert signal is not None
    assert "sentiment" not in signal["long_signals"]
    assert "sentiment" not in signal["short_signals"]
    # No TA-Lib ADX: 5 base checks minus sentiment = 4 slots
    assert signal["confluence_total_slots"] == 4
    assert signal["confluence_total_slots"] == config.get_confluence_max_slots("TEST")
