"""Tests for BacktestOrderManager fill and rejection behavior."""

from __future__ import annotations

from datetime import datetime

import pandas as pd
import pytz

from src.backtest.backtest_broker import BacktestBroker, FillEvent
from src.backtest.backtest_order_manager import BacktestOrderManager


NY_TZ = pytz.timezone("America/New_York")


def _bar(ts: str, open_px: float, close_px: float, high_px: float | None = None, low_px: float | None = None) -> pd.Series:
    timestamp_et = pd.Timestamp(ts, tz=NY_TZ)
    high = max(open_px, close_px) if high_px is None else high_px
    low = min(open_px, close_px) if low_px is None else low_px
    return pd.Series({"timestamp_et": timestamp_et, "open": open_px, "high": high, "low": low, "close": close_px})


def _config(slippage=0.0, spread=False, allow_short=True, reject_if_no_next_bar=True):
    return {
        "run": {"allow_short": allow_short},
        "execution_model": {
            "slippage_bps_per_side": slippage,
            "use_spread_model": spread,
            "spread_bps_default": 0.5,
            "reject_if_no_next_bar": reject_if_no_next_bar,
        },
        "risk_simulation": {"intraday_margin_multiplier": 4.0},
    }


def test_market_buy_fills_at_next_bar_open():
    broker = BacktestBroker(initial_equity=10000.0, config=_config())
    manager = BacktestOrderManager(broker, _config())
    manager.submit_market_order("SPY", 10, "buy")
    fills = manager.process_pending_orders(
        _bar("2026-01-05 10:00:00", 100.0, 100.0),
        _bar("2026-01-05 10:01:00", 101.0, 101.0),
    )
    assert len(fills) == 1
    assert abs(fills[0].fill_price - 101.0) < 0.0001


def test_market_sell_fills_at_next_bar_open():
    broker = BacktestBroker(initial_equity=10000.0, config=_config())
    manager = BacktestOrderManager(broker, _config())
    manager.submit_market_order("SPY", 10, "sell")
    fills = manager.process_pending_orders(
        _bar("2026-01-05 10:00:00", 100.0, 100.0),
        _bar("2026-01-05 10:01:00", 99.0, 99.0),
    )
    assert len(fills) == 1
    assert abs(fills[0].fill_price - 99.0) < 0.0001


def test_slippage_applied_for_buy_and_sell():
    cfg = _config(slippage=1.0, spread=False)
    broker = BacktestBroker(initial_equity=10000.0, config=cfg)
    manager = BacktestOrderManager(broker, cfg)
    manager.submit_market_order("SPY", 1, "buy")
    buy_fills = manager.process_pending_orders(
        _bar("2026-01-05 10:00:00", 100.0, 100.0),
        _bar("2026-01-05 10:01:00", 100.0, 100.0),
    )
    manager.submit_market_order("SPY", 1, "sell")
    sell_fills = manager.process_pending_orders(
        _bar("2026-01-05 10:01:00", 100.0, 100.0),
        _bar("2026-01-05 10:02:00", 100.0, 100.0),
    )
    assert abs(buy_fills[0].fill_price - 100.01) < 0.0001
    assert abs(sell_fills[0].fill_price - 99.99) < 0.0001


def test_spread_model_applied_correctly():
    cfg = _config(slippage=0.0, spread=True)
    broker = BacktestBroker(initial_equity=10000.0, config=cfg)
    manager = BacktestOrderManager(broker, cfg)
    manager.submit_market_order("SPY", 1, "buy")
    fills = manager.process_pending_orders(
        _bar("2026-01-05 10:00:00", 100.0, 100.0),
        _bar("2026-01-05 10:01:00", 100.0, 100.0),
    )
    assert abs(fills[0].fill_price - 100.0025) < 0.0001


def test_order_rejected_if_no_next_bar_and_configured():
    cfg = _config(reject_if_no_next_bar=True)
    broker = BacktestBroker(initial_equity=10000.0, config=cfg)
    manager = BacktestOrderManager(broker, cfg)
    manager.submit_market_order("SPY", 1, "buy")
    fills = manager.process_pending_orders(_bar("2026-01-05 15:59:00", 100.0, 100.0), next_bar=None)
    assert fills == []
    assert manager.get_open_orders() == []


def test_close_all_positions_creates_closing_orders():
    cfg = _config()
    broker = BacktestBroker(initial_equity=10000.0, config=cfg)
    broker.apply_fill(
        FillEvent("seed", "SPY", 3, "buy", 100.0, datetime(2026, 1, 5, 10, 0, 0))
    )
    manager = BacktestOrderManager(broker, cfg)
    orders = manager.close_all_positions()
    assert len(orders) == 1
    assert orders[0].side == "sell"
    assert orders[0].qty == 3


def test_close_all_positions_handles_empty_position_list():
    cfg = _config()
    broker = BacktestBroker(initial_equity=10000.0, config=cfg)
    manager = BacktestOrderManager(broker, cfg)
    orders = manager.close_all_positions(reason="daily_loss_intraday")
    assert orders == []


def test_submit_forced_exit_fills_immediately():
    cfg = _config()
    broker = BacktestBroker(initial_equity=10000.0, config=cfg)
    broker.apply_fill(
        FillEvent("seed", "SPY", 2, "buy", 100.0, datetime(2026, 1, 5, 10, 0, 0))
    )
    manager = BacktestOrderManager(broker, cfg)
    fill = manager.submit_forced_exit(
        symbol="SPY",
        qty=2,
        side="sell",
        fill_price=99.5,
        filled_at=datetime(2026, 1, 5, 10, 1, 0),
        exit_reason="hard_stop",
    )
    assert fill.exit_reason == "hard_stop"
    assert broker.get_position("SPY") is None


def test_trailing_stop_sell_triggers_after_pullback_from_high():
    cfg = _config()
    broker = BacktestBroker(initial_equity=10000.0, config=cfg)
    broker.apply_fill(FillEvent("seed", "SPY", 1, "buy", 100.0, datetime(2026, 1, 5, 10, 0, 0)))
    manager = BacktestOrderManager(broker, cfg)
    order = manager.submit_trailing_stop_order("SPY", 1, "sell", trail_percent=1.0)
    order.exit_reason = "trailing_stop"

    no_trigger = manager.process_trailing_stops(_bar("2026-01-05 10:01:00", 102.0, 102.0, high_px=102.0, low_px=101.5))
    assert no_trigger == []

    fills = manager.process_trailing_stops(_bar("2026-01-05 10:02:00", 101.0, 101.0, high_px=101.0, low_px=100.9))
    assert len(fills) == 1
    assert fills[0].exit_reason == "trailing_stop"
    assert broker.get_position("SPY") is None


def test_trailing_stop_buy_triggers_after_bounce_from_low():
    cfg = _config()
    broker = BacktestBroker(initial_equity=10000.0, config=cfg)
    broker.apply_fill(FillEvent("seed", "SPY", 1, "sell", 100.0, datetime(2026, 1, 5, 10, 0, 0)))
    manager = BacktestOrderManager(broker, cfg)
    order = manager.submit_trailing_stop_order("SPY", 1, "buy", trail_percent=1.0)
    order.exit_reason = "trailing_stop"

    no_trigger = manager.process_trailing_stops(_bar("2026-01-05 10:01:00", 98.0, 98.0, high_px=98.2, low_px=98.0))
    assert no_trigger == []

    fills = manager.process_trailing_stops(_bar("2026-01-05 10:02:00", 99.3, 99.3, high_px=99.3, low_px=99.1))
    assert len(fills) == 1
    assert fills[0].exit_reason == "trailing_stop"
    assert broker.get_position("SPY") is None


def test_trailing_stop_does_not_activate_until_min_profit_threshold():
    cfg = _config()
    broker = BacktestBroker(initial_equity=10000.0, config=cfg)
    broker.apply_fill(FillEvent("seed", "SPY", 1, "buy", 100.0, datetime(2026, 1, 5, 10, 0, 0)))
    manager = BacktestOrderManager(broker, cfg)
    order = manager.submit_trailing_stop_order(
        "SPY",
        1,
        "sell",
        trail_percent=1.0,
        entry_price=100.0,
        min_profit_activation_pct=0.3,
    )
    order.exit_reason = "trailing_stop"

    # Pullback below the theoretical trigger should not fire because max favorable
    # move has not reached +0.3% from entry yet.
    inactive_fills = manager.process_trailing_stops(
        _bar("2026-01-05 10:01:00", 100.0, 100.0, high_px=100.2, low_px=99.1)
    )
    assert inactive_fills == []

    manager.process_trailing_stops(_bar("2026-01-05 10:02:00", 100.4, 100.4, high_px=100.4, low_px=100.1))
    active_fills = manager.process_trailing_stops(_bar("2026-01-05 10:03:00", 99.3, 99.3, high_px=99.5, low_px=99.2))
    assert len(active_fills) == 1
