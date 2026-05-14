"""Tests for broker/order_executor.py — protective stop after entry fill (P0-2)."""

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
from alpaca.trading.enums import OrderSide, OrderStatus, OrderType
from alpaca.trading.requests import StopOrderRequest

from broker.order_executor import BrokerOrderExecutor


def _short_signal():
    d = SimpleNamespace(value="SHORT")
    return SimpleNamespace(
        symbol="BTC/USD",
        direction=d,
        entry_price=100.0,
        stop_loss=105.0,
        qty=0.01,
    )


def _long_signal():
    d = SimpleNamespace(value="LONG")
    return SimpleNamespace(
        symbol="SPY",
        direction=d,
        entry_price=100.0,
        stop_loss=95.0,
        qty=10.0,
    )


def test_submit_order_places_protective_stop_after_fill():
    alpaca = MagicMock()
    ex = BrokerOrderExecutor(alpaca_client=alpaca)
    ex.client = MagicMock()

    limit_order = MagicMock()
    limit_order.id = "lim-1"
    ex.client.submit_order.return_value = limit_order

    filled = MagicMock()
    filled.status = OrderStatus.FILLED
    filled.filled_qty = "10"
    filled.filled_avg_price = "100"
    ex.client.get_order_by_id.return_value = filled

    pos = MagicMock()
    pos.qty = "10"
    ex.client.get_open_position.return_value = pos
    ex.client.get_orders.return_value = []

    with patch.object(ex, "_await_fill", return_value=filled):
        ex.submit_order(_long_signal(), retry_market=False)

    calls = ex.client.submit_order.call_args_list
    assert len(calls) >= 2
    second = calls[1][0][0]
    assert isinstance(second, StopOrderRequest)
    assert second.type == OrderType.STOP
    assert second.time_in_force.value == "gtc"
    assert float(second.stop_price) <= 95.01


def test_submit_bracket_without_take_profit_uses_limit_then_stop_path():
    alpaca = MagicMock()
    ex = BrokerOrderExecutor(alpaca_client=alpaca)
    ex.client = MagicMock()
    limit_order = MagicMock()
    limit_order.id = "b1"
    ex.client.submit_order.return_value = limit_order
    filled = MagicMock(status=OrderStatus.FILLED, filled_qty="5", filled_avg_price="50")
    ex.client.get_order_by_id.return_value = filled
    ex.client.get_open_position.return_value = MagicMock(qty="5")
    ex.client.get_orders.return_value = []
    sig = _long_signal()
    sig.qty = 5.0
    sig.entry_price = 50.0
    sig.stop_loss = 48.0
    sig.take_profit = None
    with patch.object(ex, "_await_fill", return_value=filled):
        ex.submit_bracket_order(sig)
    types = [c[0][0].type for c in ex.client.submit_order.call_args_list]
    assert OrderType.LIMIT in types
    assert OrderType.STOP in types


def test_crypto_short_entry_rejected(monkeypatch):
    monkeypatch.setattr("broker.order_executor.config.is_crypto_market", lambda: True)
    alpaca = MagicMock()
    ex = BrokerOrderExecutor(alpaca_client=alpaca)
    ex.client = MagicMock()
    r = ex.submit_order(_short_signal(), retry_market=False)
    assert r.approved is False
    assert "long-only" in (r.reason or "").lower()
    ex.client.submit_order.assert_not_called()


def test_crypto_fractional_market_order_uses_ioc(monkeypatch):
    from alpaca.trading.enums import TimeInForce
    from alpaca.trading.requests import MarketOrderRequest

    monkeypatch.setattr("broker.order_executor.config.is_crypto_market", lambda: True)
    d = SimpleNamespace(value="LONG")
    sig = SimpleNamespace(
        symbol="BTC/USD",
        direction=d,
        entry_price=100_000.0,
        stop_loss=99_000.0,
        qty=0.0001,
        fractional=True,
        notional=None,
    )
    alpaca = MagicMock()
    ex = BrokerOrderExecutor(alpaca_client=alpaca)
    ex.client = MagicMock()
    filled = MagicMock(status=OrderStatus.FILLED, filled_qty="0.0001", filled_avg_price="100000")
    ex.client.submit_order.return_value = MagicMock(id="o1")
    ex.client.get_order_by_id.return_value = filled
    with patch.object(ex, "_await_fill", return_value=filled):
        ex.submit_order(sig, retry_market=False)
    req = ex.client.submit_order.call_args[0][0]
    assert isinstance(req, MarketOrderRequest)
    assert req.time_in_force == TimeInForce.IOC
