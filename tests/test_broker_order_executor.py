"""Tests for broker/order_executor.py — entry path + protective exits.

The default `submit_order` routes whole-share equities with a positive
``take_profit`` through a **single bracket order** (Alpaca holds entry +
stop + TP atomically). Signals without a TP keep the legacy path: limit
entry + standalone GTC stop after fill. Crypto and fractional positions
go through the soft-stop / soft-tp evaluator.

These tests exercise each branch explicitly so a future regression in
either path is caught.
"""

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
from alpaca.trading.enums import OrderClass, OrderSide, OrderStatus, OrderType
from alpaca.trading.requests import LimitOrderRequest, StopOrderRequest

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


def _long_signal(take_profit=None):
    """Long equity signal. ``take_profit=None`` exercises the limit+stop path;
    ``take_profit=<float>`` exercises the bracket-order path."""
    d = SimpleNamespace(value="LONG")
    return SimpleNamespace(
        symbol="SPY",
        direction=d,
        entry_price=100.0,
        stop_loss=95.0,
        qty=10.0,
        take_profit=take_profit,
    )


def _wire_filled_client(ex):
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
    return filled


def test_submit_order_no_tp_places_protective_stop_after_fill(monkeypatch):
    """Legacy path: TP absent → limit entry + standalone GTC stop after fill."""
    monkeypatch.setattr("broker.order_executor.config.is_crypto_market", lambda: False)
    alpaca = MagicMock()
    ex = BrokerOrderExecutor(alpaca_client=alpaca)
    ex.client = MagicMock()
    filled = _wire_filled_client(ex)

    with patch.object(ex, "_await_fill", return_value=filled):
        ex.submit_order(_long_signal(take_profit=None), retry_market=False)

    calls = ex.client.submit_order.call_args_list
    assert len(calls) >= 2, (
        "Expected limit entry + standalone protective stop, got: "
        f"{[type(c[0][0]).__name__ for c in calls]}"
    )
    # First call is the limit entry (not a bracket since take_profit is None).
    first = calls[0][0][0]
    assert isinstance(first, LimitOrderRequest)
    assert getattr(first, "order_class", None) != OrderClass.BRACKET
    # Subsequent call is the protective stop.
    stop_reqs = [c[0][0] for c in calls if isinstance(c[0][0], StopOrderRequest)]
    assert stop_reqs, "Protective StopOrderRequest was never submitted"
    s = stop_reqs[0]
    assert s.type == OrderType.STOP
    assert s.time_in_force.value == "gtc"
    assert float(s.stop_price) <= 95.01


def test_submit_order_with_tp_routes_through_bracket(monkeypatch):
    """New path: TP > 0 on a whole-share equity entry → single bracket order."""
    monkeypatch.setattr("broker.order_executor.config.is_crypto_market", lambda: False)
    alpaca = MagicMock()
    ex = BrokerOrderExecutor(alpaca_client=alpaca)
    ex.client = MagicMock()
    filled = _wire_filled_client(ex)

    with patch.object(ex, "_await_fill", return_value=filled):
        result = ex.submit_order(_long_signal(take_profit=110.0), retry_market=False)

    calls = ex.client.submit_order.call_args_list
    # Bracket entry is *one* submit_order call (Alpaca attaches stop + TP
    # as child legs atomically). No standalone StopOrderRequest is needed.
    assert len(calls) == 1, (
        "Bracket path should submit exactly one parent order, got: "
        f"{[type(c[0][0]).__name__ for c in calls]}"
    )
    req = calls[0][0][0]
    assert isinstance(req, LimitOrderRequest)
    assert req.order_class == OrderClass.BRACKET
    # Stop + TP carried as child requests.
    assert req.stop_loss is not None
    assert float(req.stop_loss.stop_price) == pytest.approx(95.0)
    assert req.take_profit is not None
    assert float(req.take_profit.limit_price) == pytest.approx(110.0)
    # No standalone protective stop should have been submitted.
    assert not any(isinstance(c[0][0], StopOrderRequest) for c in calls)
    # ExecutionResult should mark metadata.bracket=True with tp_attached.
    assert result.metadata.get("bracket") is True
    assert result.metadata.get("tp_attached") is True


def test_submit_order_with_tp_skips_bracket_for_crypto(monkeypatch):
    """Crypto entries never use brackets (Alpaca crypto rejects them).

    Even with a positive TP, the crypto path goes through the fractional
    market+IOC entry, and exits are managed by the soft-stop evaluator.
    """
    monkeypatch.setattr("broker.order_executor.config.is_crypto_market", lambda: True)
    alpaca = MagicMock()
    ex = BrokerOrderExecutor(alpaca_client=alpaca)
    ex.client = MagicMock()
    filled = MagicMock(status=OrderStatus.FILLED, filled_qty="0.5", filled_avg_price="100")
    ex.client.submit_order.return_value = MagicMock(id="o1")
    ex.client.get_order_by_id.return_value = filled

    d = SimpleNamespace(value="LONG")
    sig = SimpleNamespace(
        symbol="BTC/USD",
        direction=d,
        entry_price=100.0,
        stop_loss=95.0,
        qty=0.5,
        take_profit=110.0,
        fractional=True,
        notional=None,
    )
    with patch.object(ex, "_await_fill", return_value=filled):
        ex.submit_order(sig, retry_market=False)
    # No bracket order should have been submitted on crypto.
    for c in ex.client.submit_order.call_args_list:
        req = c[0][0]
        assert getattr(req, "order_class", None) != OrderClass.BRACKET
    # And a soft stop+TP should have been registered.
    assert "BTC/USD" in ex.soft_stops
    assert ex.soft_stops["BTC/USD"]["take_profit"] == 110.0


def test_submit_bracket_without_take_profit_uses_limit_then_stop_path(monkeypatch):
    """Whole-share equity bracket with no TP → limit entry + standalone GTC stop.

    Must pin ``is_crypto_market=False`` so the test is deterministic regardless
    of the developer's shell ``ASSET_MARKET`` env var. With crypto active the
    protective leg would (correctly) be the soft-stop table, not a broker stop —
    see ``test_submit_bracket_without_take_profit_on_crypto_registers_soft_stop``.
    """
    monkeypatch.setattr("broker.order_executor.config.is_crypto_market", lambda: False)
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
    # The limit entry should NOT have been marked as a bracket — TP was None,
    # so we go through the legacy "limit + standalone stop" route.
    limits = [c[0][0] for c in ex.client.submit_order.call_args_list if c[0][0].type == OrderType.LIMIT]
    assert getattr(limits[0], "order_class", None) != OrderClass.BRACKET


def test_submit_bracket_without_take_profit_on_crypto_registers_soft_stop(monkeypatch):
    """Crypto bracket with no TP → limit entry + soft-stop registration.

    Alpaca crypto rejects broker-side stops, so the safe behaviour is to land
    the entry as a limit order and register a soft stop the heartbeat
    evaluator will trip. This test guarantees the no-TP path is never silently
    *unprotected* on crypto.
    """
    monkeypatch.setattr("broker.order_executor.config.is_crypto_market", lambda: True)
    alpaca = MagicMock()
    ex = BrokerOrderExecutor(alpaca_client=alpaca)
    ex.client = MagicMock()
    limit_order = MagicMock()
    limit_order.id = "b1"
    ex.client.submit_order.return_value = limit_order
    filled = MagicMock(status=OrderStatus.FILLED, filled_qty="5", filled_avg_price="50")
    ex.client.get_order_by_id.return_value = filled

    sig = SimpleNamespace(
        symbol="BTC/USD",
        direction=SimpleNamespace(value="LONG"),
        entry_price=50.0,
        stop_loss=48.0,
        qty=5.0,
        take_profit=None,
    )
    with patch.object(ex, "_await_fill", return_value=filled):
        ex.submit_bracket_order(sig)

    types = [c[0][0].type for c in ex.client.submit_order.call_args_list]
    assert OrderType.LIMIT in types
    # No broker-side StopOrderRequest on crypto.
    assert OrderType.STOP not in types
    # But a soft stop *must* be registered so the position is not unprotected.
    assert "BTC/USD" in ex.soft_stops, (
        "submit_bracket_order with no TP on crypto MUST register a soft stop; "
        "leaving a position unprotected here would be a P0 regression."
    )
    assert ex.soft_stops["BTC/USD"]["stop"] == pytest.approx(48.0)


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
