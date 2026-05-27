"""Order lifecycle orchestration."""

from __future__ import annotations

import asyncio
import logging
from typing import Any


LOGGER = logging.getLogger(__name__)


class Executor:
    """Executes accepted strategy signals and manages software exits."""

    def __init__(
        self,
        alpaca_client: Any,
        order_manager: Any,
        risk_manager: Any,
        config: dict[str, Any],
        notifier: Any | None = None,
    ) -> None:
        self.alpaca_client = alpaca_client
        self.order_manager = order_manager
        self.risk_manager = risk_manager
        self.config = config
        self.notifier = notifier
        self.entry_orders: dict[str, dict[str, Any]] = {}
        self.active_stop_order_id: str | None = None

    def execute_signal(
        self,
        signal: str,
        symbol: str,
        current_price: float,
        daily_vol: float,
        vix_spot: float,
        boundary_pct: float,
    ) -> Any | None:
        """Submit a market entry for LONG/SHORT/REVERSE signals after risk checks."""
        if signal == "NONE":
            return None
        side = "buy" if "LONG" in signal else "sell"
        if signal.startswith("REVERSE"):
            self.close_position(symbol, "signal_reversal")

        equity = self.alpaca_client.get_equity()
        qty = self.risk_manager.calculate_position_size(equity, current_price, daily_vol, vix_spot)
        notional = qty * current_price
        approved, reason = self.risk_manager.check_order(symbol, qty, side, notional, vix_spot=vix_spot)
        if not approved:
            LOGGER.info("Order rejected by risk manager: %s", reason)
            return None

        order = self.order_manager.submit_market_order(symbol, qty, side)
        order_id = str(getattr(order, "id", ""))
        self.entry_orders[order_id] = {
            "symbol": symbol,
            "qty": qty,
            "side": side,
            "trail_percent": boundary_pct * 100.0,
        }
        LOGGER.info("Submitted %s market order for %s qty=%s id=%s", side, symbol, qty, order_id)
        if self.notifier is not None:
            self._fire_and_forget(self.notifier.order_submitted(symbol, side, qty, "market", order_id))
        return order

    async def on_trade_update(self, trade_update: Any) -> None:
        """Handle fill updates and submit OTO trailing stops for filled entries."""
        event = str(getattr(trade_update, "event", "")).lower()
        order = getattr(trade_update, "order", trade_update)
        order_id = str(getattr(order, "id", ""))
        if event != "fill" or order_id not in self.entry_orders:
            return

        entry = self.entry_orders.pop(order_id)
        fill_price = float(getattr(order, "filled_avg_price", getattr(order, "limit_price", 0.0)) or 0.0)
        position_side = "long" if entry["side"] == "buy" else "short"
        self.risk_manager.register_entry(entry["symbol"], position_side, fill_price, entry["qty"])
        stop_side = "sell" if entry["side"] == "buy" else "buy"
        stop_order = self.order_manager.submit_trailing_stop_order(
            entry["symbol"],
            entry["qty"],
            stop_side,
            entry["trail_percent"],
        )
        self.active_stop_order_id = str(getattr(stop_order, "id", ""))
        if self.notifier is not None:
            self._fire_and_forget(
                self.notifier.order_filled(entry["symbol"], entry["side"], entry["qty"], fill_price, order_id)
            )

    def close_position(self, symbol: str, exit_reason: str) -> Any:
        """Cancel open stops and submit a market close through Alpaca."""
        self.order_manager.cancel_all_orders()
        result = self.order_manager.close_position(symbol)
        LOGGER.info("Closed %s position due to %s", symbol, exit_reason)
        return result

    def handle_exit_signal(
        self,
        symbol: str,
        side: str,
        entry_price: float,
        exit_price: float,
        qty: int,
        exit_reason: str,
    ) -> Any:
        result = self.close_position(symbol, exit_reason)
        direction = 1 if side.lower() in {"long", "buy"} else -1
        pnl_usd = (exit_price - entry_price) * qty * direction
        pnl_pct = ((exit_price - entry_price) / entry_price) * 100.0 * direction if entry_price else 0.0
        self.risk_manager.update_pnl(pnl_usd)
        self.risk_manager.clear_entry(symbol)
        if self.notifier is not None:
            self._fire_and_forget(
                self.notifier.position_closed(symbol, side, entry_price, exit_price, qty, pnl_usd, pnl_pct, exit_reason)
            )
        return result

    def flatten_eod(self) -> Any:
        LOGGER.info("EOD flatten: closing all positions")
        return self.order_manager.close_all_positions()

    @staticmethod
    def _fire_and_forget(coro: Any) -> None:
        try:
            asyncio.create_task(coro)
        except RuntimeError:
            LOGGER.debug("No running event loop for executor notification")
