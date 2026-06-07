"""Tests for BacktestExecutor signal, fill, and exit behavior."""

from __future__ import annotations

import pandas as pd
import pytz

from src.backtest.backtest_broker import BacktestBroker
from src.backtest.backtest_executor import BacktestExecutor
from src.backtest.event_replay import Bar, worst_case_price_for_side
from src.backtest.backtest_order_manager import BacktestOrderManager
from src.risk.risk_manager import RiskManager


NY_TZ = pytz.timezone("America/New_York")


def _bar(ts: str, open_px: float, close_px: float, high_px: float | None = None, low_px: float | None = None) -> pd.Series:
    high_value = max(open_px, close_px) if high_px is None else high_px
    low_value = min(open_px, close_px) if low_px is None else low_px
    return pd.Series(
        {
            "timestamp_et": pd.Timestamp(ts, tz=NY_TZ),
            "open": open_px,
            "high": high_value,
            "low": low_value,
            "close": close_px,
        }
    )


def _strategy_config():
    return {
        "symbol": "SPY",
        "position_sizing": {
            "target_daily_vol_pct": 2.0,
            "max_leverage": 4.0,
            "max_position_pct_of_equity": 1.0,
        },
        "risk_manager": {
            "max_daily_loss_pct": 2.0,
            "max_open_positions": 1,
            "max_vix_regime_entry": 80.0,
            "vix_elevated_threshold": 40.0,
            "vix_elevated_size_multiplier": 1.5,
            "emergency_stop_vix": 60.0,
            "hard_stop_pct": 1.0,
        },
    }


def _backtest_config():
    return {
        "run": {"allow_short": True},
        "execution_model": {
            "slippage_bps_per_side": 0.0,
            "use_spread_model": False,
            "spread_bps_default": 0.0,
            "reject_if_no_next_bar": True,
        },
        "risk_simulation": {"intraday_margin_multiplier": 4.0},
    }


def test_long_signal_creates_order_and_trade_logs_exit_reason():
    strategy_cfg = _strategy_config()
    bt_cfg = _backtest_config()
    broker = BacktestBroker(10000.0, bt_cfg)
    order_manager = BacktestOrderManager(broker, bt_cfg)
    risk_manager = RiskManager(strategy_cfg, broker, order_manager, notifier=None)
    risk_manager.initialise_session()
    executor = BacktestExecutor(broker, order_manager, risk_manager, strategy_cfg)
    executor.set_context(run_id="r1", fold_id=1, window_type="test", params_hash="abc")

    entry_bar = _bar("2026-01-05 10:00:00", 100.0, 100.0)
    next_bar = _bar("2026-01-05 10:01:00", 101.0, 101.0)
    boundaries = {"avg_daily_return": 0.01}
    executor.handle_signal("LONG", entry_bar, boundaries, vwap=100.0, vix=18.0)
    executor.process_fills(entry_bar, next_bar)

    exit_bar = _bar("2026-01-05 10:30:00", 103.0, 103.0)
    exit_fill_bar = _bar("2026-01-05 10:31:00", 104.0, 104.0)
    executor.handle_exit("boundary_exit", exit_bar, crossed_session_vwap=True)
    executor.process_fills(exit_bar, exit_fill_bar)

    trades = executor.get_trade_log()
    assert len(trades) == 1
    assert trades[0]["exit_reason"] == "boundary_exit"
    assert trades[0]["crossed_session_vwap"] is True
    assert trades[0]["window_type"] == "test"
    assert trades[0]["fold_id"] == 1


def test_risk_rejection_prevents_order_creation():
    strategy_cfg = _strategy_config()
    strategy_cfg["risk_manager"]["max_open_positions"] = 0
    bt_cfg = _backtest_config()
    broker = BacktestBroker(10000.0, bt_cfg)
    order_manager = BacktestOrderManager(broker, bt_cfg)
    risk_manager = RiskManager(strategy_cfg, broker, order_manager, notifier=None)
    risk_manager.initialise_session()
    executor = BacktestExecutor(broker, order_manager, risk_manager, strategy_cfg)

    bar = _bar("2026-01-05 10:00:00", 100.0, 100.0)
    executor.handle_signal("LONG", bar, {"avg_daily_return": 0.01}, vwap=100.0, vix=18.0)
    orders = executor.get_order_log()
    assert len(orders) == 1
    assert orders[0]["status"] == "rejected"


def test_backtest_executor_registers_and_clears_entry_state():
    strategy_cfg = _strategy_config()
    bt_cfg = _backtest_config()
    broker = BacktestBroker(10000.0, bt_cfg)
    order_manager = BacktestOrderManager(broker, bt_cfg)
    risk_manager = RiskManager(strategy_cfg, broker, order_manager, notifier=None)
    risk_manager.initialise_session()
    executor = BacktestExecutor(broker, order_manager, risk_manager, strategy_cfg)

    entry_bar = _bar("2026-01-05 10:00:00", 100.0, 100.0)
    next_bar = _bar("2026-01-05 10:01:00", 101.0, 101.0)
    executor.handle_signal("LONG", entry_bar, {"avg_daily_return": 0.01}, vwap=100.0, vix=18.0)
    executor.process_fills(entry_bar, next_bar)
    assert risk_manager.current_position_entry_price is not None
    assert risk_manager.current_position_side == "long"

    exit_bar = _bar("2026-01-05 10:30:00", 103.0, 103.0)
    exit_fill_bar = _bar("2026-01-05 10:31:00", 104.0, 104.0)
    executor.handle_exit("boundary_exit", exit_bar)
    executor.process_fills(exit_bar, exit_fill_bar)
    assert risk_manager.current_position_entry_price is None


def test_trade_log_records_vwap_take_profit_exit_reason():
    strategy_cfg = _strategy_config()
    bt_cfg = _backtest_config()
    broker = BacktestBroker(10000.0, bt_cfg)
    order_manager = BacktestOrderManager(broker, bt_cfg)
    risk_manager = RiskManager(strategy_cfg, broker, order_manager, notifier=None)
    risk_manager.initialise_session()
    executor = BacktestExecutor(broker, order_manager, risk_manager, strategy_cfg)

    entry_bar = _bar("2026-01-05 10:00:00", 100.0, 100.0)
    next_bar = _bar("2026-01-05 10:01:00", 101.0, 101.0)
    executor.handle_signal("LONG", entry_bar, {"avg_daily_return": 0.01}, vwap=100.0, vix=18.0)
    executor.process_fills(entry_bar, next_bar)

    exit_bar = _bar("2026-01-05 10:15:00", 102.0, 102.0)
    exit_fill_bar = _bar("2026-01-05 10:16:00", 101.5, 101.5)
    executor.handle_exit("vwap_take_profit", exit_bar, crossed_session_vwap=True)
    executor.process_fills(exit_bar, exit_fill_bar)

    trades = executor.get_trade_log()
    assert len(trades) == 1
    assert trades[0]["exit_reason"] == "vwap_take_profit"
    assert trades[0]["crossed_session_vwap"] is True


def test_backtest_executor_force_flattens_on_hard_stop_breach():
    strategy_cfg = _strategy_config()
    bt_cfg = _backtest_config()
    broker = BacktestBroker(10000.0, bt_cfg)
    order_manager = BacktestOrderManager(broker, bt_cfg)
    risk_manager = RiskManager(strategy_cfg, broker, order_manager, notifier=None)
    risk_manager.initialise_session()
    executor = BacktestExecutor(broker, order_manager, risk_manager, strategy_cfg)

    entry_bar = _bar("2026-01-05 10:00:00", 100.0, 100.0)
    next_bar = _bar("2026-01-05 10:01:00", 100.0, 100.0)
    executor.handle_signal("LONG", entry_bar, {"avg_daily_return": 0.01}, vwap=100.0, vix=18.0)
    executor.process_fills(entry_bar, next_bar)

    hard_stop_bar = _bar("2026-01-05 10:02:00", 99.0, 99.5, high_px=100.0, low_px=98.5)
    should_skip_bar = executor.pre_bar_risk_checks(hard_stop_bar, worst_case_price=98.5)
    assert should_skip_bar is True
    trades = executor.get_trade_log()
    assert len(trades) == 1
    assert trades[0]["exit_reason"] == "hard_stop"


def test_worst_case_price_helper_uses_bar_extremes_by_side():
    bar = Bar(high=510.0, low=490.0, close=500.0, volume=1000.0)
    assert worst_case_price_for_side(bar, "long") == 490.0
    assert worst_case_price_for_side(bar, "short") == 510.0


def test_trailing_stop_exit_records_trailing_reason():
    strategy_cfg = _strategy_config()
    bt_cfg = _backtest_config()
    broker = BacktestBroker(10000.0, bt_cfg)
    order_manager = BacktestOrderManager(broker, bt_cfg)
    risk_manager = RiskManager(strategy_cfg, broker, order_manager, notifier=None)
    risk_manager.initialise_session()
    executor = BacktestExecutor(broker, order_manager, risk_manager, strategy_cfg)

    entry_bar = _bar("2026-01-05 10:00:00", 100.0, 100.0, high_px=100.5, low_px=99.8)
    next_bar = _bar("2026-01-05 10:01:00", 101.0, 101.0, high_px=101.2, low_px=100.8)
    executor.handle_signal("LONG", entry_bar, {"avg_daily_return": 0.01}, vwap=100.0, vix=18.0)
    executor.process_fills(entry_bar, next_bar)

    first_trailing_bar = _bar("2026-01-05 10:02:00", 103.0, 103.0, high_px=103.0, low_px=102.2)
    assert executor.process_trailing_stops(first_trailing_bar) is False
    second_trailing_bar = _bar("2026-01-05 10:03:00", 102.0, 102.0, high_px=102.1, low_px=101.8)
    assert executor.process_trailing_stops(second_trailing_bar) is True

    trades = executor.get_trade_log()
    assert len(trades) == 1
    assert trades[0]["exit_reason"] == "trailing_stop"


def test_trailing_stop_waits_for_profit_activation_threshold():
    strategy_cfg = _strategy_config()
    strategy_cfg["trailing_stop"] = {"min_profit_activation_pct": 0.3}
    bt_cfg = _backtest_config()
    broker = BacktestBroker(10000.0, bt_cfg)
    order_manager = BacktestOrderManager(broker, bt_cfg)
    risk_manager = RiskManager(strategy_cfg, broker, order_manager, notifier=None)
    risk_manager.initialise_session()
    executor = BacktestExecutor(broker, order_manager, risk_manager, strategy_cfg)

    entry_bar = _bar("2026-01-05 10:00:00", 100.0, 100.0, high_px=100.2, low_px=99.9)
    next_bar = _bar("2026-01-05 10:01:00", 100.0, 100.0, high_px=100.2, low_px=99.9)
    executor.handle_signal("LONG", entry_bar, {"avg_daily_return": 0.01}, vwap=100.0, vix=18.0)
    executor.process_fills(entry_bar, next_bar)

    assert executor.process_trailing_stops(_bar("2026-01-05 10:02:00", 100.0, 100.0, high_px=100.2, low_px=99.1)) is False
    assert executor.get_trade_log() == []

    assert executor.process_trailing_stops(_bar("2026-01-05 10:03:00", 100.5, 100.5, high_px=100.5, low_px=100.2)) is False
    assert executor.process_trailing_stops(_bar("2026-01-05 10:04:00", 99.3, 99.3, high_px=99.5, low_px=99.2)) is True
    assert len(executor.get_trade_log()) == 1
