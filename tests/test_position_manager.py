"""Tests for position_manager.py — PDT counter, kill switches, can_trade()."""

from datetime import datetime, timedelta
from unittest.mock import MagicMock, patch

import pytest

import config
from position_manager import PositionManager


@pytest.fixture
def pm(tmp_path):
    """Create a PositionManager with mocked dependencies."""
    from logger import TradeLogger
    from notifier import Notifier
    from order_executor import OrderExecutor

    trade_logger = TradeLogger(db_path=str(tmp_path / "test.db"))
    notifier = MagicMock(spec=Notifier)
    executor = MagicMock(spec=OrderExecutor)
    executor.get_positions.return_value = []

    return PositionManager(
        trade_logger=trade_logger,
        notifier=notifier,
        executor=executor,
    )


def test_is_flat_initially(pm):
    """Should be flat with no positions."""
    assert pm.is_flat() is True


def test_has_position(pm):
    """has_position should track added positions."""
    pm.positions["TSLA"] = {"qty": 10, "entry_price": 250.0, "side": "long"}
    assert pm.has_position("TSLA") is True
    assert pm.has_position("NVDA") is False


def test_add_position(pm):
    """add_position should record in local state and trade journal."""
    trade_id = pm.add_position(
        symbol="AAPL", qty=5, entry_price=190.0, side="long",
        stop=187.0, target=194.5,
    )
    assert trade_id is not None
    assert pm.has_position("AAPL")
    assert not pm.is_flat()


def test_pdt_trades_remaining_empty(pm):
    """With no trades, should return full PDT allowance."""
    remaining = pm.pdt_trades_remaining()
    assert remaining == config.MAX_DAY_TRADES_ROLLING_5_DAYS


def test_pdt_trades_remaining_after_trades(pm):
    """PDT remaining should decrease after day trades."""
    # Log some day trades
    t1 = pm.trade_logger.log_entry(
        symbol="TSLA", entry_price=250, qty=10, side="long", stop=245, target=260,
    )
    pm.trade_logger.log_exit(t1, exit_price=260, pnl=100, is_day_trade=True)

    remaining = pm.pdt_trades_remaining()
    assert remaining == config.MAX_DAY_TRADES_ROLLING_5_DAYS - 1


def test_can_trade_basic(pm):
    """Should allow trading with clean state."""
    assert pm.can_trade() is True


def test_can_trade_halt(pm):
    """Should block when halt flag is set."""
    pm._halt_trading = True
    assert pm.can_trade() is False


def test_can_trade_eod(pm):
    """Should block when EOD flag is set."""
    pm._eod_no_new_entries = True
    assert pm.can_trade() is False


def test_can_trade_daily_loss_limit(pm):
    """Should halt when daily loss exceeds limit."""
    limit_amount = config.CAPITAL_USD * config.MAX_DAILY_LOSS_PCT
    # Log a big loss
    t1 = pm.trade_logger.log_entry(
        symbol="TSLA", entry_price=250, qty=100, side="long", stop=245, target=260,
    )
    pm.trade_logger.log_exit(t1, exit_price=240, pnl=-(limit_amount + 1))

    result = pm.can_trade()
    assert result is False
    assert pm._halt_trading is True
    pm.notifier.notify_kill_switch.assert_called()
    pm.executor.close_all_positions.assert_called()


def test_can_trade_consecutive_losses(pm):
    """Should trigger cooldown after consecutive losses."""
    for i in range(config.CONSECUTIVE_LOSS_LIMIT):
        tid = pm.trade_logger.log_entry(
            symbol=f"SYM{i}", entry_price=100, qty=1, side="long", stop=95, target=110,
        )
        pm.trade_logger.log_exit(tid, exit_price=95, pnl=-5.0)

    result = pm.can_trade()
    assert result is False
    assert pm._cooldown_until is not None
    pm.notifier.notify_kill_switch.assert_called()


def test_can_trade_max_trades_today(pm):
    """Should block after MAX_TRADES_PER_DAY round-trips."""
    for i in range(config.MAX_TRADES_PER_DAY):
        tid = pm.trade_logger.log_entry(
            symbol=f"SYM{i}", entry_price=100, qty=1, side="long", stop=95, target=110,
        )
        pm.trade_logger.log_exit(tid, exit_price=105, pnl=5.0)

    result = pm.can_trade()
    assert result is False


def test_can_trade_max_trades_today_counts_open_entries(pm):
    """Should block once MAX_TRADES_PER_DAY entries are opened, even if still open."""
    for i in range(config.MAX_TRADES_PER_DAY):
        pm.trade_logger.log_entry(
            symbol=f"OPEN{i}", entry_price=100, qty=1, side="long", stop=95, target=110,
        )

    result = pm.can_trade()
    assert result is False


def test_can_trade_pdt_exhausted(pm):
    """Should block when PDT trades are exhausted."""
    for i in range(config.MAX_DAY_TRADES_ROLLING_5_DAYS):
        tid = pm.trade_logger.log_entry(
            symbol=f"PDT{i}", entry_price=100, qty=1, side="long", stop=95, target=110,
        )
        pm.trade_logger.log_exit(tid, exit_price=105, pnl=5.0, is_day_trade=True)

    assert pm.pdt_trades_remaining() == 0
    assert pm.can_trade() is False


def test_begin_eod_monitoring(pm):
    """EOD monitoring should set the no-new-entries flag."""
    pm.begin_eod_monitoring()
    assert pm._eod_no_new_entries is True
    assert pm.can_trade() is False


def test_force_close_all(pm):
    """force_close_all should close positions and clear state."""
    pm.positions["TSLA"] = {"qty": 10, "entry_price": 250, "side": "long", "unrealized_pnl": 5.0}
    pm.force_close_all()
    assert len(pm.positions) == 0
    pm.executor.cancel_all_orders.assert_called()
    pm.executor.close_all_positions.assert_called()


def test_reset_daily_state(pm):
    """reset should clear all flags and positions."""
    pm._halt_trading = True
    pm._eod_no_new_entries = True
    pm._cooldown_until = datetime.utcnow()
    pm.positions["TEST"] = {}

    pm.reset_daily_state()

    assert pm._halt_trading is False
    assert pm._eod_no_new_entries is False
    assert pm._cooldown_until is None
    assert len(pm.positions) == 0


def test_sync_detects_closed_positions(pm):
    """sync() should detect positions closed via API."""
    pm.positions["TSLA"] = {
        "qty": 10, "entry_price": 250, "side": "long", "unrealized_pnl": 0,
    }
    # API returns empty -> position was closed
    pm.executor.get_positions.return_value = []
    pm.sync()
    assert "TSLA" not in pm.positions


def test_get_day_pnl_empty(pm):
    """Day P&L should be 0 with no trades."""
    assert pm.get_day_pnl() == 0.0


def test_generate_eod_report(pm):
    """EOD report should call notifier."""
    pm.generate_eod_report()
    pm.notifier.notify_eod_summary.assert_called_once()
