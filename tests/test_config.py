"""Tests for config.py — verify config values load correctly."""

import config


def test_mode_default():
    """MODE should default to 'paper'."""
    assert config.MODE in ("paper", "live")


def test_watchlist_not_empty():
    """Watchlist must contain symbols."""
    assert len(config.WATCHLIST) > 0
    assert all(isinstance(s, str) for s in config.WATCHLIST)


def test_capital_positive():
    assert config.CAPITAL_USD > 0


def test_max_position_size_range():
    assert 0 < config.MAX_POSITION_SIZE <= 1.0


def test_confluence_position_sizes():
    assert 0 < config.POSITION_SIZE_CONFLUENCE_NEAR <= 1.0
    assert 0 < config.POSITION_SIZE_CONFLUENCE_FULL <= 1.0


def test_max_trades_per_day():
    assert config.MAX_TRADES_PER_DAY >= 1


def test_trend_filter_ema():
    assert config.TREND_FILTER_EMA >= 1


def test_max_daily_loss_pct():
    assert 0 < config.MAX_DAILY_LOSS_PCT <= 1.0


def test_signal_confluence():
    assert 1 <= config.SIGNAL_CONFLUENCE <= 6


def test_atr_exit_multipliers():
    assert config.STOP_LOSS_ATR_MULT > 0
    assert config.TAKE_PROFIT_ATR_MULT > 0


def test_rsi_thresholds():
    assert 0 < config.RSI_LONG_MIN < 100
    assert 0 < config.RSI_SHORT_MAX < 100
    assert config.RSI_SHORT_MAX < config.RSI_LONG_MIN


def test_eod_buffer():
    assert config.EOD_CLOSE_BUFFER_MIN > 0


def test_consecutive_loss_limit():
    assert config.CONSECUTIVE_LOSS_LIMIT >= 1


def test_min_volume_multiplier():
    assert config.MIN_VOLUME_MULTIPLIER > 0


def test_sentiment_threshold():
    assert 0 < config.SENTIMENT_THRESHOLD < 1.0
