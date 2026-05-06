"""Alpaca order placement wrapper — always uses bracket/OCO orders with stop and target."""

import logging
from typing import Any, Dict, Optional

from alpaca.trading.client import TradingClient
from alpaca.trading.enums import OrderSide, OrderType, TimeInForce
from alpaca.trading.requests import (
    ClosePositionRequest,
    MarketOrderRequest,
)

import config

logger = logging.getLogger(__name__)


class OrderExecutor:
    """Wraps Alpaca Trading API. Every entry uses bracket orders with stop + target."""

    def __init__(self) -> None:
        self.client = TradingClient(
            api_key=config.ALPACA_KEY,
            secret_key=config.ALPACA_SECRET,
            paper=config.MODE == "paper",
        )
        # Set on submit_bracket_order return None; cleared at start of each submit
        self._last_order_skip_reason: Optional[str] = None

    @property
    def last_order_skip_reason(self) -> Optional[str]:
        """When submit_bracket_order returns None, explains why (else None)."""
        return self._last_order_skip_reason

    def _get_account(self) -> Optional[Any]:
        """Fetch the current Alpaca account."""
        try:
            return self.client.get_account()
        except Exception as e:
            logger.error("Failed to get account: %s", e)
            return None

    def _is_market_open(self) -> bool:
        """Check if the market is currently open."""
        try:
            clock = self.client.get_clock()
            return clock.is_open
        except Exception as e:
            logger.error("Failed to check market clock: %s", e)
            return False

    def _position_fraction(self, symbol: str, confluence: int) -> float:
        """Fraction of capital to deploy using per-ticker settings."""
        _ = confluence  # kept for call-site compatibility and future scaling logic
        return config.get_position_size_pct(symbol)

    def _calculate_position_size(self, symbol: str, price: float, confluence: int) -> float:
        """Share quantity for Alpaca fractional orders (rounded to 2 decimals).

        Uses ``CAPITAL_USD * position_size_pct(symbol)`` vs ``price``. Confluence is
        ignored for sizing (see ``_position_fraction``).
        """
        max_dollar = config.CAPITAL_USD * self._position_fraction(symbol, confluence)
        qty = round(max_dollar / price, 2)
        return max(qty, 0.0)

    def submit_bracket_order(
        self,
        symbol: str,
        side: str,
        price: float,
        atr: float,
        confluence: int = 0,
        position_size_pct: Optional[float] = None,
    ) -> Optional[Dict[str, Any]]:
        """Submit a bracket (OCO) order with stop loss and take profit.

        Args:
            symbol: Ticker symbol.
            side: 'long' or 'short'.
            price: Current market price for position sizing.
            atr: ATR(14) value for stop/target calculation.
            confluence: Passed for logging / API compatibility; sizing uses ``position_size_pct`` or ticker default.
            position_size_pct: Fraction of ``CAPITAL_USD`` to deploy; ``None`` uses ``get_position_size_pct(symbol)``.

        Returns:
            Dict with order details or None on failure.
        """
        self._last_order_skip_reason = None

        # Pre-flight: market open check
        if not self._is_market_open():
            self._last_order_skip_reason = "Market closed (order not sent)"
            logger.warning("Market is closed — order for %s not submitted", symbol)
            return None

        # Pre-flight: buying power check
        account = self._get_account()
        if account is None:
            self._last_order_skip_reason = "Could not load Alpaca account"
            return None

        buying_power = float(account.buying_power)
        if position_size_pct is not None:
            max_dollar = config.CAPITAL_USD * float(position_size_pct)
            qty = round(max_dollar / price, 2)
            qty = max(qty, 0.0)
        else:
            qty = self._calculate_position_size(symbol, price, confluence)
        if qty <= 0:
            self._last_order_skip_reason = "Position size 0 (capital/price in config)"
            logger.warning("Position size 0 for %s @ %.2f — skipping", symbol, price)
            return None

        order_cost = qty * price
        if order_cost > buying_power:
            self._last_order_skip_reason = "Insufficient buying power"
            logger.warning(
                "Insufficient buying power for %s: need $%.2f, have $%.2f",
                symbol, order_cost, buying_power,
            )
            return None

        stop_mult = config.get_stop_atr_mult(symbol)
        target_mult = config.get_target_atr_mult(symbol)
        # Calculate stop and target
        if side == "long":
            stop_price = round(price - (atr * stop_mult), 2)
            take_profit = round(price + (atr * target_mult), 2)
            order_side = OrderSide.BUY
        else:
            stop_price = round(price + (atr * stop_mult), 2)
            take_profit = round(price - (atr * target_mult), 2)
            order_side = OrderSide.SELL

        # Ensure prices are positive
        stop_price = max(stop_price, 0.01)
        take_profit = max(take_profit, 0.01)

        try:
            order_request = MarketOrderRequest(
                symbol=symbol,
                qty=float(qty),
                side=order_side,
                type=OrderType.MARKET,
                time_in_force=TimeInForce.DAY,
                order_class="bracket",
                stop_loss={"stop_price": stop_price},
                take_profit={"limit_price": take_profit},
            )
            order = self.client.submit_order(order_request)
            logger.info(
                "Bracket order submitted: %s %s %.4g @ %.2f | stop=%.2f target=%.2f | order_id=%s",
                side, symbol, qty, price, stop_price, take_profit, order.id,
            )
            return {
                "order_id": str(order.id),
                "symbol": symbol,
                "side": side,
                "qty": qty,
                "price": price,
                "stop": stop_price,
                "target": take_profit,
                "status": str(order.status),
            }
        except Exception as e:
            self._last_order_skip_reason = f"Alpaca order error: {type(e).__name__}"
            logger.error("Failed to submit bracket order for %s: %s", symbol, e)
            return None

    def cancel_all_orders(self) -> bool:
        """Cancel all open orders."""
        try:
            self.client.cancel_orders()
            logger.info("All open orders cancelled")
            return True
        except Exception as e:
            logger.error("Failed to cancel all orders: %s", e)
            return False

    def close_all_positions(self) -> bool:
        """Close all open positions."""
        try:
            self.client.close_all_positions(cancel_orders=True)
            logger.info("All positions closed")
            return True
        except Exception as e:
            logger.error("Failed to close all positions: %s", e)
            return False

    def close_position(self, symbol: str) -> bool:
        """Close a specific position by symbol."""
        try:
            self.client.close_position(symbol)
            logger.info("Position closed: %s", symbol)
            return True
        except Exception as e:
            logger.error("Failed to close position %s: %s", symbol, e)
            return False

    def get_positions(self) -> list:
        """Return all current positions from Alpaca."""
        try:
            return self.client.get_all_positions()
        except Exception as e:
            logger.error("Failed to get positions: %s", e)
            return []

    def get_clock(self) -> Optional[Any]:
        """Return the Alpaca market clock."""
        try:
            return self.client.get_clock()
        except Exception as e:
            logger.error("Failed to get clock: %s", e)
            return None
