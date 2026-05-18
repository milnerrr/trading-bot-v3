"""DEPRECATED: legacy long-only OCO executor; superseded by :mod:`broker.order_executor`.

This module is no longer used by the live runtime (`main.py` imports
``broker.order_executor.BrokerOrderExecutor`` instead). It is kept only to
support legacy tests (`tests/test_order_executor.py`,
`tests/test_position_manager.py`). Do not import it from new code. A
``DeprecationWarning`` is emitted at import time so accidental usage surfaces.
"""

import logging
import time
import warnings
from typing import Any, Dict, Optional, Tuple

warnings.warn(
    "order_executor.OrderExecutor is deprecated; use broker.order_executor.BrokerOrderExecutor",
    DeprecationWarning,
    stacklevel=2,
)

from alpaca.trading.client import TradingClient
from alpaca.trading.enums import OrderClass, OrderSide, OrderStatus, OrderType, TimeInForce
from alpaca.trading.requests import (
    ClosePositionRequest,
    LimitOrderRequest,
    MarketOrderRequest,
    StopLossRequest,
    TakeProfitRequest,
)

import config

logger = logging.getLogger(__name__)

# Market entries should fill quickly; OCO attaches only after FILLED status.
ENTRY_FILL_POLL_SEC = 0.25
ENTRY_FILL_TIMEOUT_SEC = 120.0


class OrderExecutor:
    """Alpaca Trading API wrapper (long-only): DAY market entry, then DAY OCO sell on fill."""

    def __init__(self) -> None:
        self.client = TradingClient(
            api_key=config.ALPACA_KEY,
            secret_key=config.ALPACA_SECRET,
            paper=config.MODE == "paper",
        )
        # Set when submit_bracket_order returns None; cleared at start of each submit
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
        """Share quantity for fractional entry (rounded to 2 decimals)."""
        max_dollar = config.CAPITAL_USD * self._position_fraction(symbol, confluence)
        qty = round(max_dollar / price, 2)
        return max(qty, 0.0)

    def _atr_exit_prices(self, symbol: str, entry_price: float, atr: float) -> Tuple[float, float]:
        """Stop and take-profit for a long, from ATR and config multipliers."""
        stop_mult = config.get_stop_atr_mult(symbol)
        target_mult = config.get_target_atr_mult(symbol)
        stop_price = max(round(entry_price - (atr * stop_mult), 2), 0.01)
        take_profit = max(round(entry_price + (atr * target_mult), 2), 0.01)
        return stop_price, take_profit

    def _wait_market_buy_filled(
        self, order_id: str, timeout_sec: float = ENTRY_FILL_TIMEOUT_SEC
    ) -> Tuple[Optional[float], Optional[float], Optional[str]]:
        """Poll until entry is filled; return (filled_qty, filled_avg_price, error_reason).

        ``filled_avg_price`` may be None if the API omits it (fallback to signal price).
        """
        deadline = time.monotonic() + timeout_sec
        terminal_bad = {
            OrderStatus.CANCELED,
            OrderStatus.EXPIRED,
            OrderStatus.REJECTED,
            OrderStatus.STOPPED,
        }
        while time.monotonic() < deadline:
            try:
                o = self.client.get_order_by_id(order_id)
            except Exception as e:
                logger.warning("get_order_by_id %s: %s — retrying", order_id, e)
                time.sleep(ENTRY_FILL_POLL_SEC)
                continue

            st = o.status
            if st == OrderStatus.FILLED:
                fq = o.filled_qty
                qty = float(fq) if fq is not None else 0.0
                if qty <= 0:
                    return None, None, "entry FILLED but filled_qty is 0"
                fap = o.filled_avg_price
                entry_px = float(fap) if fap not in (None, "") else None
                return qty, entry_px, None

            if st in terminal_bad:
                try:
                    st_val = st.value if hasattr(st, "value") else str(st)
                except Exception:
                    st_val = str(st)
                return None, None, f"entry order terminal state: {st_val}"

            time.sleep(ENTRY_FILL_POLL_SEC)

        # Timeout — best-effort cancel of the dangling entry order
        try:
            self.client.cancel_order_by_id(order_id)
        except Exception as e:
            logger.warning("cancel_order_by_id after entry timeout failed: %s", e)

        return None, None, f"entry fill timeout ({timeout_sec:.0f}s)"

    def _submit_long_oco_day(
        self,
        symbol: str,
        qty: float,
        stop_price: float,
        take_profit: float,
    ) -> Tuple[Optional[Any], Optional[str]]:
        """Submit sell OCO (limit TP + stop) with time_in_force=day."""
        try:
            oco_req = LimitOrderRequest(
                symbol=symbol,
                qty=float(qty),
                side=OrderSide.SELL,
                time_in_force=TimeInForce.DAY,
                order_class=OrderClass.OCO,
                take_profit=TakeProfitRequest(limit_price=float(take_profit)),
                stop_loss=StopLossRequest(stop_price=float(stop_price)),
            )
            oco = self.client.submit_order(oco_req)
            return oco, None
        except Exception as e:
            return None, f"OCO submission failed: {type(e).__name__}: {e}"

    # Public name kept for callers — implements post-fill OCO, not Alpaca bracket entries.
    def submit_bracket_order(
        self,
        symbol: str,
        side: str,
        price: float,
        atr: float,
        confluence: int = 0,
        position_size_pct: Optional[float] = None,
    ) -> Optional[Dict[str, Any]]:
        """Submit a long DAY market entry; on fill attach a DAY OCO (stop + target from ATR).

        Short entries are disabled (Alpaca fractional short constraints / user scope).

        Returns:
            Dict with order ids, filled qty/price, stop/target — or None on failure.
        """
        self._last_order_skip_reason = None

        if side != "long":
            self._last_order_skip_reason = "Shorting disabled — long-only mode"
            logger.warning("%s — skipping order", self._last_order_skip_reason)
            return None

        if not self._is_market_open():
            self._last_order_skip_reason = "Market closed (order not sent)"
            logger.warning("Market is closed — order for %s not submitted", symbol)
            return None

        account = self._get_account()
        if account is None:
            self._last_order_skip_reason = "Could not load Alpaca account"
            return None

        buying_power = float(account.buying_power)
        if position_size_pct is not None:
            max_dollar = config.CAPITAL_USD * float(position_size_pct)
            qty_request = round(max_dollar / price, 2)
            qty_request = max(qty_request, 0.0)
        else:
            qty_request = self._calculate_position_size(symbol, price, confluence)

        if qty_request <= 0:
            self._last_order_skip_reason = "Position size 0 (capital/price in config)"
            logger.warning("Position size 0 for %s @ %.2f — skipping", symbol, price)
            return None

        order_cost = qty_request * price
        if order_cost > buying_power:
            self._last_order_skip_reason = "Insufficient buying power"
            logger.warning(
                "Insufficient buying power for %s: need $%.2f, have $%.2f",
                symbol,
                order_cost,
                buying_power,
            )
            return None

        stop_price, take_profit = self._atr_exit_prices(symbol, price, atr)

        try:
            entry_req = MarketOrderRequest(
                symbol=symbol,
                qty=float(qty_request),
                side=OrderSide.BUY,
                type=OrderType.MARKET,
                time_in_force=TimeInForce.DAY,
            )
            entry = self.client.submit_order(entry_req)
            entry_id = str(entry.id)
            logger.info(
                "Market entry submitted: BUY %s %.4g | stop_plan=%.2f target_plan=%.2f | entry_order_id=%s",
                symbol,
                qty_request,
                stop_price,
                take_profit,
                entry_id,
            )
        except Exception as e:
            self._last_order_skip_reason = f"Alpaca entry error: {type(e).__name__}"
            logger.error("Failed to submit market entry for %s: %s", symbol, e)
            return None

        filled_qty, fill_avg, wait_err = self._wait_market_buy_filled(entry_id)
        if wait_err or filled_qty is None:
            self._last_order_skip_reason = wait_err or "entry did not fill"
            logger.error("Entry fill failed for %s: %s", symbol, self._last_order_skip_reason)
            return None

        entry_price = fill_avg if fill_avg is not None and fill_avg > 0 else float(price)
        stop_price, take_profit = self._atr_exit_prices(symbol, entry_price, atr)

        oco, oco_err = self._submit_long_oco_day(symbol, filled_qty, stop_price, take_profit)
        if oco is None:
            self._last_order_skip_reason = oco_err or "OCO failed"
            logger.error(
                "CRITICAL: %s long filled (%.4g sh) but OCO failed: %s — position is unprotected",
                symbol,
                filled_qty,
                self._last_order_skip_reason,
            )
            return None

        logger.info(
            "OCO exit attached: SELL %s %.4g DAY | stop=%.2f target=%.2f | oco_order_id=%s",
            symbol,
            filled_qty,
            stop_price,
            take_profit,
            oco.id,
        )
        return {
            "order_id": entry_id,
            "oco_order_id": str(oco.id),
            "symbol": symbol,
            "side": "long",
            "qty": filled_qty,
            "price": entry_price,
            "stop": stop_price,
            "target": take_profit,
            "status": str(oco.status),
        }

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
