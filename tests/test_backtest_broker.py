"""Tests for BacktestBroker account and PnL behavior."""

from __future__ import annotations

from datetime import datetime

from src.backtest.backtest_broker import BacktestBroker, FillEvent


def _fill(order_id: str, side: str, qty: int, price: float) -> FillEvent:
    return FillEvent(
        order_id=order_id,
        symbol="SPY",
        qty=qty,
        side=side,
        fill_price=price,
        filled_at=datetime(2026, 1, 5, 10, 0, 0),
    )


def _config():
    return {"risk_simulation": {"intraday_margin_multiplier": 4.0}}


def test_initial_equity_cash_and_buying_power():
    broker = BacktestBroker(initial_equity=10000.0, config=_config())
    account = broker.get_account()
    assert account["equity"] == 10000.0
    assert account["cash"] == 10000.0
    assert account["buying_power"] == 40000.0


def test_long_fill_updates_cash_position_equity():
    broker = BacktestBroker(initial_equity=10000.0, config=_config())
    broker.apply_fill(_fill("o1", "buy", 10, 100.0))
    pos = broker.get_position("SPY")
    assert pos is not None
    assert pos.qty == 10
    assert abs(broker.cash - 9000.0) < 0.001
    assert abs(broker.get_equity() - 10000.0) < 0.001


def test_short_fill_updates_cash_position_equity():
    broker = BacktestBroker(initial_equity=10000.0, config=_config())
    broker.apply_fill(_fill("o1", "sell", 5, 100.0))
    pos = broker.get_position("SPY")
    assert pos is not None
    assert pos.qty == -5
    assert abs(broker.cash - 10500.0) < 0.001
    assert abs(broker.get_equity() - 10000.0) < 0.001


def test_mark_to_market_updates_unrealised_pnl():
    broker = BacktestBroker(initial_equity=10000.0, config=_config())
    broker.apply_fill(_fill("o1", "buy", 10, 100.0))
    broker.mark_to_market("SPY", 110.0, datetime(2026, 1, 5, 10, 1, 0))
    account = broker.get_account()
    assert abs(account["unrealised_pnl"] - 100.0) < 0.001
    assert abs(account["equity"] - 10100.0) < 0.001


def test_closing_position_books_realised_pnl():
    broker = BacktestBroker(initial_equity=10000.0, config=_config())
    broker.apply_fill(_fill("o1", "buy", 10, 100.0))
    broker.apply_fill(_fill("o2", "sell", 10, 110.0))
    account = broker.get_account()
    assert broker.get_position("SPY") is None
    assert abs(account["realised_pnl"] - 100.0) < 0.001
    assert abs(account["equity"] - 10100.0) < 0.001


def test_buying_power_respects_intraday_margin_cap():
    broker = BacktestBroker(initial_equity=10000.0, config=_config())
    broker.apply_fill(_fill("o1", "buy", 10, 100.0))
    account = broker.get_account()
    assert abs(account["buying_power"] - 39000.0) < 0.001


def test_daily_reset_preserves_cumulative_equity():
    broker = BacktestBroker(initial_equity=10000.0, config=_config())
    broker.apply_fill(_fill("o1", "buy", 10, 100.0))
    broker.mark_to_market("SPY", 110.0, datetime(2026, 1, 5, 10, 1, 0))
    before_reset = broker.get_equity()
    broker.reset_session()
    after_reset = broker.get_equity()
    assert abs(before_reset - after_reset) < 0.001
    assert abs(broker.session_start_equity - after_reset) < 0.001
