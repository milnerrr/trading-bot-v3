"""Tests for logger.py — SQLite trade journal operations."""

import os
import tempfile

import pytest

from logger import TradeLogger


@pytest.fixture
def trade_logger(tmp_path):
    """Create a TradeLogger with a temporary database."""
    db_path = str(tmp_path / "test_trades.db")
    return TradeLogger(db_path=db_path)


def test_init_creates_db(trade_logger):
    """Database file should be created on init."""
    assert os.path.exists(trade_logger.db_path)


def test_log_entry(trade_logger):
    """log_entry should return a valid trade ID."""
    trade_id = trade_logger.log_entry(
        symbol="TSLA",
        entry_price=250.00,
        qty=10,
        side="long",
        stop=245.00,
        target=257.50,
        trigger_signals="vwap=True,ema=True,rsi=True,vol=True,sent=True",
        sentiment_score=0.72,
    )
    assert trade_id is not None
    assert trade_id > 0


def test_log_exit(trade_logger):
    """log_exit should update the trade with exit data."""
    trade_id = trade_logger.log_entry(
        symbol="NVDA", entry_price=800.00, qty=2,
        side="long", stop=790.00, target=815.00,
    )
    trade_logger.log_exit(trade_id, exit_price=815.00, pnl=30.00)
    # Verify via get_trades_today
    trades = trade_logger.get_trades_today()
    closed = [t for t in trades if t["id"] == trade_id]
    assert len(closed) == 1
    assert closed[0]["status"] == "closed"
    assert closed[0]["pnl"] == 30.00


def test_get_trades_today(trade_logger):
    """Should return trades entered today."""
    trade_logger.log_entry(
        symbol="AAPL", entry_price=190.00, qty=5,
        side="long", stop=187.00, target=194.50,
    )
    trades = trade_logger.get_trades_today()
    assert len(trades) >= 1
    assert trades[0]["symbol"] == "AAPL"


def test_get_daily_pnl_empty(trade_logger):
    """Daily P&L should be 0 with no trades."""
    assert trade_logger.get_daily_pnl() == 0.0


def test_get_daily_pnl_with_trades(trade_logger):
    """Daily P&L should sum closed trades."""
    t1 = trade_logger.log_entry(
        symbol="TSLA", entry_price=250.00, qty=10,
        side="long", stop=245.00, target=257.50,
    )
    trade_logger.log_exit(t1, exit_price=255.00, pnl=50.00)

    t2 = trade_logger.log_entry(
        symbol="NVDA", entry_price=800.00, qty=2,
        side="long", stop=790.00, target=815.00,
    )
    trade_logger.log_exit(t2, exit_price=795.00, pnl=-10.00)

    assert trade_logger.get_daily_pnl() == 40.00


def test_get_consecutive_losses_none(trade_logger):
    """No trades = 0 consecutive losses."""
    assert trade_logger.get_consecutive_losses() == 0


def test_get_consecutive_losses(trade_logger):
    """Should count consecutive losses from most recent trade backwards."""
    # Win, then 3 losses
    t1 = trade_logger.log_entry(
        symbol="A", entry_price=100, qty=1, side="long", stop=95, target=110,
    )
    trade_logger.log_exit(t1, exit_price=110, pnl=10.0)

    for sym in ["B", "C", "D"]:
        tid = trade_logger.log_entry(
            symbol=sym, entry_price=100, qty=1, side="long", stop=95, target=110,
        )
        trade_logger.log_exit(tid, exit_price=95, pnl=-5.0)

    assert trade_logger.get_consecutive_losses() == 3


def test_get_day_trades_rolling(trade_logger):
    """Day trades should be returned for the rolling window."""
    t1 = trade_logger.log_entry(
        symbol="TSLA", entry_price=250.00, qty=10,
        side="long", stop=245.00, target=257.50,
    )
    trade_logger.log_exit(t1, exit_price=255.00, pnl=50.00, is_day_trade=True)
    day_trades = trade_logger.get_day_trades_rolling_5_days()
    assert len(day_trades) >= 1


def test_get_open_trade_by_symbol(trade_logger):
    """Should return the open trade for a symbol."""
    trade_logger.log_entry(
        symbol="META", entry_price=500.00, qty=3,
        side="short", stop=510.00, target=487.50,
    )
    open_trade = trade_logger.get_open_trade_by_symbol("META")
    assert open_trade is not None
    assert open_trade["symbol"] == "META"
    assert open_trade["status"] == "open"

    # Non-existent symbol
    assert trade_logger.get_open_trade_by_symbol("XYZ") is None


def test_get_trades_summary_today(trade_logger):
    """Summary should include counts, P&L, and win rate."""
    t1 = trade_logger.log_entry(
        symbol="TSLA", entry_price=250, qty=10, side="long", stop=245, target=260,
    )
    trade_logger.log_exit(t1, exit_price=260, pnl=100.0)

    t2 = trade_logger.log_entry(
        symbol="NVDA", entry_price=800, qty=2, side="long", stop=790, target=815,
    )
    trade_logger.log_exit(t2, exit_price=790, pnl=-20.0)

    summary = trade_logger.get_trades_summary_today()
    assert summary["trades"] == 2
    assert summary["wins"] == 1
    assert summary["losses"] == 1
    assert summary["total_pnl"] == 80.0
    assert summary["win_rate"] == 0.5
