"""Tests for order_executor.py — position sizing and entry + OCO exit flow."""

from unittest.mock import MagicMock, patch

import pytest
from alpaca.trading.enums import OrderClass, OrderStatus, OrderType

import config
from archive.legacy_executors.order_executor import OrderExecutor


@pytest.fixture
def executor():
    """Create an OrderExecutor with mocked Alpaca client."""
    with patch("archive.legacy_executors.order_executor.TradingClient") as MockClient:
        ex = OrderExecutor()
        ex.client = MockClient.return_value
        yield ex


def _expected_qty(symbol: str, price: float) -> float:
    return round(config.CAPITAL_USD * config.get_position_size_pct(symbol) / price, 2)


def test_calculate_position_size_confluence_5(executor):
    """Per-ticker size uses position_size_pct override."""
    price = 10.0
    assert executor._calculate_position_size("QQQ", price, 5) == _expected_qty("QQQ", price)


def test_calculate_position_size_confluence_4(executor):
    """Sizing still uses ticker override regardless of confluence."""
    price = 10.0
    assert executor._calculate_position_size("AMZN", price, 4) == _expected_qty("AMZN", price)


def test_calculate_position_size_fallback(executor):
    """Unknown ticker falls back to DEFAULT_CONFIG position size."""
    price = 10.0
    assert executor._calculate_position_size("UNKNOWN", price, 3) == _expected_qty(
        "UNKNOWN", price
    )


def test_calculate_position_size_expensive_stock(executor):
    """Very high price vs model capital may still yield a small fractional qty."""
    price = 20_000.0
    expected = round(config.CAPITAL_USD * config.get_position_size_pct("QQQ") / price, 2)
    assert executor._calculate_position_size("QQQ", price, 5) == expected


def test_calculate_position_size_cheap_stock(executor):
    """Should handle cheap stocks correctly."""
    price = 1.0
    qty = executor._calculate_position_size("AMZN", price, 4)
    assert qty == _expected_qty("AMZN", price)


def test_submit_bracket_order_market_closed(executor):
    """Should return None when market is closed."""
    mock_clock = MagicMock()
    mock_clock.is_open = False
    executor.client.get_clock.return_value = mock_clock

    result = executor.submit_bracket_order(
        symbol="TSLA", side="long", price=250.0, atr=5.0, confluence=4,
    )
    assert result is None
    assert executor.last_order_skip_reason == "Market closed (order not sent)"


def test_submit_bracket_position_size_pct_override(executor):
    mock_clock = MagicMock()
    mock_clock.is_open = True
    executor.client.get_clock.return_value = mock_clock
    mock_account = MagicMock()
    mock_account.buying_power = "200000"
    executor.client.get_account.return_value = mock_account

    entry = MagicMock()
    entry.id = "entry-ovr"
    oco = MagicMock()
    oco.id = "oco-ovr"
    oco.status = "accepted"
    executor.client.submit_order.side_effect = [entry, oco]

    filled_state = MagicMock()
    filled_state.status = OrderStatus.FILLED
    expect_qty = round(config.CAPITAL_USD * 0.03 / 10.0, 2)
    filled_state.filled_qty = str(expect_qty)
    filled_state.filled_avg_price = "10.0"
    executor.client.get_order_by_id.return_value = filled_state

    executor.submit_bracket_order(
        symbol="AMZN",
        side="long",
        price=10.0,
        atr=0.50,
        confluence=6,
        position_size_pct=0.03,
    )
    entry_req = executor.client.submit_order.call_args_list[0][0][0]
    assert entry_req.qty == expect_qty
    assert entry_req.type == OrderType.MARKET


def test_submit_bracket_order_long_market_then_oco(executor):
    mock_clock = MagicMock()
    mock_clock.is_open = True
    executor.client.get_clock.return_value = mock_clock

    mock_account = MagicMock()
    # Must exceed model position notional (CAPITAL_USD * max_single_position)
    mock_account.buying_power = "200000"
    executor.client.get_account.return_value = mock_account

    mock_entry = MagicMock()
    mock_entry.id = "entry-123"
    mock_oco = MagicMock()
    mock_oco.id = "oco-789"
    mock_oco.status = "accepted"
    executor.client.submit_order.side_effect = [mock_entry, mock_oco]

    eq = _expected_qty("AMZN", 10.0)
    filled_state = MagicMock()
    filled_state.status = OrderStatus.FILLED
    filled_state.filled_qty = str(eq)
    filled_state.filled_avg_price = "10.0"
    executor.client.get_order_by_id.return_value = filled_state

    result = executor.submit_bracket_order(
        symbol="AMZN", side="long", price=10.0, atr=0.50, confluence=4,
    )

    assert result is not None
    entry_req = executor.client.submit_order.call_args_list[0][0][0]
    oco_req = executor.client.submit_order.call_args_list[1][0][0]

    assert entry_req.qty == eq
    assert getattr(entry_req, "order_class", OrderClass.SIMPLE) in (None, OrderClass.SIMPLE)
    assert entry_req.type == OrderType.MARKET

    assert result["symbol"] == "AMZN"
    assert result["side"] == "long"
    assert result["stop"] == round(
        10.0 - 0.50 * config.get_stop_atr_mult("AMZN"), 2,
    )
    assert result["target"] == round(
        10.0 + 0.50 * config.get_target_atr_mult("AMZN"), 2,
    )
    assert result["order_id"] == "entry-123"
    assert result["oco_order_id"] == "oco-789"

    assert oco_req.order_class == OrderClass.OCO
    assert float(oco_req.qty) == eq


def test_submit_bracket_order_short_disabled(executor):
    mock_clock = MagicMock()
    mock_clock.is_open = True
    executor.client.get_clock.return_value = mock_clock

    result = executor.submit_bracket_order(
        symbol="TSLA", side="short", price=15.0, atr=1.0, confluence=4,
    )
    assert result is None
    assert executor.last_order_skip_reason == "Shorting disabled — long-only mode"
    executor.client.submit_order.assert_not_called()


def test_submit_bracket_order_insufficient_buying_power(executor):
    mock_clock = MagicMock()
    mock_clock.is_open = True
    executor.client.get_clock.return_value = mock_clock

    mock_account = MagicMock()
    mock_account.buying_power = "1"
    executor.client.get_account.return_value = mock_account

    result = executor.submit_bracket_order(
        symbol="TSLA", side="long", price=10.0, atr=0.5, confluence=4,
    )
    assert result is None
    assert executor.last_order_skip_reason == "Insufficient buying power"


def test_cancel_all_orders(executor):
    executor.client.cancel_orders.return_value = None
    assert executor.cancel_all_orders() is True


def test_close_all_positions(executor):
    executor.client.close_all_positions.return_value = None
    assert executor.close_all_positions() is True


def test_close_position(executor):
    executor.client.close_position.return_value = None
    assert executor.close_position("TSLA") is True


def test_get_positions(executor):
    mock_pos = MagicMock()
    mock_pos.symbol = "TSLA"
    executor.client.get_all_positions.return_value = [mock_pos]
    positions = executor.get_positions()
    assert len(positions) == 1
    assert positions[0].symbol == "TSLA"
