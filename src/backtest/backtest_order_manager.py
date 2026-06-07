"""Order manager simulator using next-bar-open fill semantics."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from itertools import count
from typing import Any

from src.backtest.backtest_broker import FillEvent


@dataclass
class BacktestOrder:
    order_id: str
    symbol: str
    qty: int
    side: str
    order_type: str
    status: str
    submitted_at: datetime
    filled_at: datetime | None = None
    fill_price: float | None = None
    parent_order_id: str | None = None
    exit_reason: str | None = None
    trail_percent: float | None = None
    trail_anchor_price: float | None = None
    trail_entry_price: float | None = None
    trail_min_profit_activation_pct: float = 0.0
    trail_is_activated: bool = False


class BacktestOrderManager:
    """Mimics the live order manager API for deterministic backtests."""

    def __init__(self, broker: Any, config: dict[str, Any]) -> None:
        self.broker = broker
        self.config = config
        self.execution_cfg = config.get("execution_model", {})
        self.run_cfg = config.get("run", {})
        self._order_counter = count(1)
        self._orders: dict[str, BacktestOrder] = {}

    def submit_market_order(self, symbol, qty, side):
        return self._submit_order(symbol=symbol, qty=int(qty), side=side, order_type="market")

    def submit_trailing_stop_order(
        self,
        symbol,
        qty,
        side,
        trail_percent,
        *,
        entry_price: float | None = None,
        min_profit_activation_pct: float = 0.0,
    ):
        pct = float(trail_percent)
        if pct <= 0:
            raise ValueError("trail_percent must be positive")
        order = self._submit_order(symbol=symbol, qty=int(qty), side=side, order_type="trailing_stop")
        order.trail_percent = pct
        order.trail_min_profit_activation_pct = max(float(min_profit_activation_pct), 0.0)
        position = self.broker.get_position(symbol)
        if position is not None:
            order.trail_anchor_price = float(position.last_price)
            if entry_price is None:
                entry_price = getattr(position, "avg_entry_price", None)
                if entry_price is None:
                    entry_price = position.last_price
        if entry_price is not None:
            order.trail_entry_price = float(entry_price)
        order.trail_is_activated = order.trail_min_profit_activation_pct <= 0.0
        return order

    def cancel_all_orders(self):
        for order in self._orders.values():
            if order.status in {"new", "accepted"}:
                order.status = "cancelled"
        return list(self._orders.values())

    def cancel_order(self, order_id: str) -> BacktestOrder | None:
        order = self._orders.get(order_id)
        if order is None:
            return None
        if order.status in {"new", "accepted"}:
            order.status = "cancelled"
        return order

    def close_all_positions(self, reason: str | None = None):
        orders = []
        for position in self.broker.get_positions():
            side = "sell" if position.qty > 0 else "buy"
            order = self.submit_market_order(position.symbol, abs(position.qty), side)
            order.exit_reason = reason
            orders.append(order)
        return orders

    def close_position(self, symbol):
        position = self.broker.get_position(symbol)
        if position is None:
            return None
        side = "sell" if position.qty > 0 else "buy"
        return self.submit_market_order(symbol, abs(position.qty), side)

    def submit_forced_exit(
        self,
        symbol: str,
        qty: int,
        side: str,
        fill_price: float,
        filled_at: datetime,
        exit_reason: str,
    ) -> FillEvent:
        order = self._submit_order(symbol=symbol, qty=int(qty), side=side, order_type="market")
        order.status = "filled"
        order.fill_price = float(fill_price)
        order.filled_at = filled_at
        order.exit_reason = exit_reason
        fill = FillEvent(
            order_id=order.order_id,
            symbol=symbol,
            qty=order.qty,
            side=order.side,
            fill_price=float(fill_price),
            filled_at=filled_at,
            exit_reason=exit_reason,
        )
        self.broker.apply_fill(fill)
        return fill

    def get_open_orders(self):
        return [order for order in self._orders.values() if order.status in {"new", "accepted"}]

    def process_pending_orders(self, current_bar, next_bar):
        _ = current_bar
        fills: list[FillEvent] = []
        for order in self.get_open_orders():
            if order.order_type != "market":
                continue
            if order.side.lower() == "sell" and order.qty > 0 and not self.run_cfg.get("allow_short", True):
                has_position = self.broker.get_position(order.symbol) is not None
                if not has_position:
                    order.status = "rejected"
                    continue
            if next_bar is None:
                if self.execution_cfg.get("reject_if_no_next_bar", True):
                    order.status = "rejected"
                    continue
                fill_price = float(current_bar["close"])
                fill_time = current_bar["timestamp_et"].to_pydatetime()
            else:
                fill_price = self._apply_price_adjustments(float(next_bar["open"]), order.side)
                fill_time = next_bar["timestamp_et"].to_pydatetime()

            order.status = "filled"
            order.fill_price = fill_price
            order.filled_at = fill_time
            fill = FillEvent(
                order_id=order.order_id,
                symbol=order.symbol,
                qty=order.qty,
                side=order.side,
                fill_price=fill_price,
                filled_at=fill_time,
                exit_reason=order.exit_reason,
            )
            self.broker.apply_fill(fill)
            fills.append(fill)
        return fills

    def process_trailing_stops(self, current_bar) -> list[FillEvent]:
        fills: list[FillEvent] = []
        bar_high = float(current_bar["high"])
        bar_low = float(current_bar["low"])
        bar_time = current_bar["timestamp_et"].to_pydatetime()
        for order in self.get_open_orders():
            if order.order_type != "trailing_stop":
                continue
            if order.trail_percent is None:
                continue
            anchor = order.trail_anchor_price
            if anchor is None:
                position = self.broker.get_position(order.symbol)
                if position is None:
                    order.status = "cancelled"
                    continue
                anchor = float(position.last_price)

            if order.side == "sell":
                anchor = max(anchor, bar_high)
                trigger_price = anchor * (1.0 - (order.trail_percent / 100.0))
                triggered = bar_low <= trigger_price
            else:
                anchor = min(anchor, bar_low)
                trigger_price = anchor * (1.0 + (order.trail_percent / 100.0))
                triggered = bar_high >= trigger_price
            order.trail_anchor_price = anchor
            if not order.trail_is_activated:
                activation_pct = float(order.trail_min_profit_activation_pct or 0.0)
                entry_price = float(order.trail_entry_price or anchor)
                if order.side == "sell":
                    activation_price = entry_price * (1.0 + (activation_pct / 100.0))
                    order.trail_is_activated = anchor >= activation_price
                else:
                    activation_price = entry_price * (1.0 - (activation_pct / 100.0))
                    order.trail_is_activated = anchor <= activation_price
            if not order.trail_is_activated:
                continue

            if not triggered:
                continue

            fill_price = self._apply_price_adjustments(trigger_price, order.side)
            order.status = "filled"
            order.fill_price = fill_price
            order.filled_at = bar_time
            fill = FillEvent(
                order_id=order.order_id,
                symbol=order.symbol,
                qty=order.qty,
                side=order.side,
                fill_price=fill_price,
                filled_at=bar_time,
                exit_reason=order.exit_reason,
            )
            self.broker.apply_fill(fill)
            fills.append(fill)
        return fills

    def _submit_order(self, symbol: str, qty: int, side: str, order_type: str) -> BacktestOrder:
        if qty <= 0:
            raise ValueError("qty must be positive")
        order = BacktestOrder(
            order_id=f"bt-order-{next(self._order_counter)}",
            symbol=symbol,
            qty=qty,
            side=str(side).lower(),
            order_type=order_type,
            status="accepted" if order_type == "trailing_stop" else "new",
            submitted_at=datetime.utcnow(),
        )
        self._orders[order.order_id] = order
        return order

    def _apply_price_adjustments(self, next_open: float, side: str) -> float:
        slippage_bps = float(self.execution_cfg.get("slippage_bps_per_side", 0.0))
        use_spread = bool(self.execution_cfg.get("use_spread_model", False))
        spread_bps = float(self.execution_cfg.get("spread_bps_default", 0.0)) if use_spread else 0.0
        side_mult = 1.0 if str(side).lower() == "buy" else -1.0
        slippage = side_mult * (slippage_bps / 10_000.0)
        half_spread = side_mult * ((spread_bps / 2.0) / 10_000.0)
        return next_open * (1.0 + slippage + half_spread)
