"""Tests for order_executor.py — position sizing and bracket order construction."""

import math
from unittest.mock import MagicMock, PropertyMock, patch

import pytest

import config
from order_executor import OrderExecutor


@pytest.fixture
def executor():
    """Create an OrderExecutor with mocked Alpaca client."""
    with patch("order_executor.TradingClient") as MockClient:
        ex = OrderExecutor()
        ex.client = MockClient.return_value
        yield ex


def test_calculate_position_size_confluence_5(executor):
    """Confluence 5 uses POSITION_SIZE_CONFLUENCE_5."""
    price = 10.0
    expected = math.floor(
        config.CAPITAL_USD * config.POSITION_SIZE_CONFLUENCE_5 / price
    )
    assert executor._calculate_position_size(price, 5) == expected


def test_calculate_position_size_confluence_4(executor):
    """Confluence 4 uses POSITION_SIZE_CONFLUENCE_4."""
    price = 10.0
    expected = math.floor(
        config.CAPITAL_USD * config.POSITION_SIZE_CONFLUENCE_4 / price
    )
    assert executor._calculate_position_size(price, 4) == expected


def test_calculate_position_size_fallback(executor):
    """Other confluence values fall back to MAX_POSITION_SIZE."""
    price = 10.0
    expected = math.floor(
        config.CAPITAL_USD * config.MAX_POSITION_SIZE / price
    )
    assert executor._calculate_position_size(price, 3) == expected


def test_calculate_position_size_expensive_stock(executor):
    """Should return 0 for stocks too expensive for the chosen allocation."""
    price = config.CAPITAL_USD * 10  # Way too expensive
    assert executor._calculate_position_size(price, 5) == 0


def test_calculate_position_size_cheap_stock(executor):
    """Should handle cheap stocks correctly."""
    price = 1.0
    qty = executor._calculate_position_size(price, 4)
    assert qty == math.floor(
        config.CAPITAL_USD * config.POSITION_SIZE_CONFLUENCE_4 / price
    )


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


def test_submit_bracket_order_long(executor):
    """Long bracket order should have correct stop/target."""
    # Mock market open
    mock_clock = MagicMock()
    mock_clock.is_open = True
    executor.client.get_clock.return_value = mock_clock

    # Mock account
    mock_account = MagicMock()
    mock_account.buying_power = "10000"
    executor.client.get_account.return_value = mock_account

    # Mock order submission
    mock_order = MagicMock()
    mock_order.id = "test-order-123"
    mock_order.status = "accepted"
    executor.client.submit_order.return_value = mock_order

    # price=$10, confluence=4 -> floor(0.08 * 1000 / 10) = 8 shares
    result = executor.submit_bracket_order(
        symbol="SOUN", side="long", price=10.0, atr=0.50, confluence=4,
    )

    assert result is not None
    assert result["symbol"] == "SOUN"
    assert result["side"] == "long"
    assert result["stop"] == round(10.0 - 0.50 * config.STOP_LOSS_ATR_MULT, 2)
    assert result["target"] == round(10.0 + 0.50 * config.TAKE_PROFIT_ATR_MULT, 2)
    assert result["order_id"] == "test-order-123"


def test_submit_bracket_order_short(executor):
    """Short bracket order should invert stop/target."""
    mock_clock = MagicMock()
    mock_clock.is_open = True
    executor.client.get_clock.return_value = mock_clock

    mock_account = MagicMock()
    mock_account.buying_power = "10000"
    executor.client.get_account.return_value = mock_account

    mock_order = MagicMock()
    mock_order.id = "test-order-456"
    mock_order.status = "accepted"
    executor.client.submit_order.return_value = mock_order

    result = executor.submit_bracket_order(
        symbol="PLTR", side="short", price=15.0, atr=1.0, confluence=4,
    )

    assert result is not None
    assert result["side"] == "short"
    # For short: stop is ABOVE entry, target is BELOW entry
    assert result["stop"] == round(15.0 + 1.0 * config.STOP_LOSS_ATR_MULT, 2)
    assert result["target"] == round(15.0 - 1.0 * config.TAKE_PROFIT_ATR_MULT, 2)


def test_submit_bracket_order_insufficient_buying_power(executor):
    """Should return None when buying power is insufficient."""
    mock_clock = MagicMock()
    mock_clock.is_open = True
    executor.client.get_clock.return_value = mock_clock

    mock_account = MagicMock()
    mock_account.buying_power = "1"  # Very low
    executor.client.get_account.return_value = mock_account

    # Price must allow qty>0 (e.g. $10 -> 16 shares) so we hit buying power, not position 0
    result = executor.submit_bracket_order(
        symbol="TSLA", side="long", price=10.0, atr=0.5, confluence=4,
    )
    assert result is None
    assert executor.last_order_skip_reason == "Insufficient buying power"


def test_cancel_all_orders(executor):
    """cancel_all_orders should call the API."""
    executor.client.cancel_orders.return_value = None
    assert executor.cancel_all_orders() is True


def test_close_all_positions(executor):
    """close_all_positions should call the API."""
    executor.client.close_all_positions.return_value = None
    assert executor.close_all_positions() is True


def test_close_position(executor):
    """close_position should call the API for a specific symbol."""
    executor.client.close_position.return_value = None
    assert executor.close_position("TSLA") is True


def test_get_positions(executor):
    """get_positions should return API positions."""
    mock_pos = MagicMock()
    mock_pos.symbol = "TSLA"
    executor.client.get_all_positions.return_value = [mock_pos]
    positions = executor.get_positions()
    assert len(positions) == 1
    assert positions[0].symbol == "TSLA"
