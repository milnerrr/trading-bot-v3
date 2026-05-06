"""Tests for order_executor.py — position sizing and bracket order construction."""

from unittest.mock import MagicMock, patch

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


def _expected_qty(symbol: str, price: float) -> float:
    return round(
        config.CAPITAL_USD * config.get_position_size_pct(symbol) / price, 2
    )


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
    """When allocation/price rounds to no tradable size, qty is 0."""
    # QQQ ~8% of $1k => $80 notional; need round(80/price,2)==0 → e.g. price 20_000
    price = 20_000.0
    assert executor._calculate_position_size("QQQ", price, 5) == 0.0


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
    mock_account.buying_power = "10000"
    executor.client.get_account.return_value = mock_account
    mock_order = MagicMock()
    mock_order.id = "ovr-id"
    mock_order.status = "accepted"
    executor.client.submit_order.return_value = mock_order

    executor.submit_bracket_order(
        symbol="AMZN",
        side="long",
        price=10.0,
        atr=0.50,
        confluence=6,
        position_size_pct=0.03,
    )
    submitted = executor.client.submit_order.call_args[0][0]
    expect_qty = round(config.CAPITAL_USD * 0.03 / 10.0, 2)
    assert submitted.qty == expect_qty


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

    # price=$10 -> round(0.08 * 1000 / 10, 2) = 8 shares (fractional-capable request)
    result = executor.submit_bracket_order(
        symbol="AMZN", side="long", price=10.0, atr=0.50, confluence=4,
    )

    assert result is not None
    submitted = executor.client.submit_order.call_args[0][0]
    assert submitted.qty == _expected_qty("AMZN", 10.0)
    assert result["symbol"] == "AMZN"
    assert result["side"] == "long"
    assert result["stop"] == round(10.0 - 0.50 * config.get_stop_atr_mult("AMZN"), 2)
    assert result["target"] == round(10.0 + 0.50 * config.get_target_atr_mult("AMZN"), 2)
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
        symbol="TSLA", side="short", price=15.0, atr=1.0, confluence=4,
    )

    assert result is not None
    assert result["side"] == "short"
    # For short: stop is ABOVE entry, target is BELOW entry
    assert result["stop"] == round(15.0 + 1.0 * config.get_stop_atr_mult("TSLA"), 2)
    assert result["target"] == round(15.0 - 1.0 * config.get_target_atr_mult("TSLA"), 2)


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
