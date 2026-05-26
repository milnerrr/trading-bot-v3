"""Tests for BacktestExecutor signal, fill, and exit behavior."""

from __future__ import annotations

import pandas as pd
import pytz

from src.backtest.backtest_broker import BacktestBroker
from src.backtest.backtest_executor import BacktestExecutor
from src.backtest.backtest_order_manager import BacktestOrderManager
from src.risk.risk_manager import RiskManager


NY_TZ = pytz.timezone("America/New_York")


def _bar(ts: str, open_px: float, close_px: float) -> pd.Series:
    return pd.Series({"timestamp_et": pd.Timestamp(ts, tz=NY_TZ), "open": open_px, "close": close_px})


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
    executor.handle_exit("vwap_exit", exit_bar)
    executor.process_fills(exit_bar, exit_fill_bar)

    trades = executor.get_trade_log()
    assert len(trades) == 1
    assert trades[0]["exit_reason"] == "vwap_exit"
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
