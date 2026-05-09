"""Order execution layer with order lifecycle controls and traceable trade IDs."""

from __future__ import annotations

import logging
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, Optional

from alpaca.trading.enums import OrderClass, OrderSide, OrderStatus, OrderType, TimeInForce
from alpaca.trading.requests import (
    GetOrdersRequest,
    LimitOrderRequest,
    MarketOrderRequest,
    StopOrderRequest,
    StopLossRequest,
    TakeProfitRequest,
)

from broker.alpaca_client import AlpacaClient

logger = logging.getLogger(__name__)


@dataclass
class ExecutionResult:
    approved: bool
    trade_id: str
    order_id: Optional[str] = None
    filled_qty: float = 0.0
    fill_price: Optional[float] = None
    status: str = "pending"
    reason: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


class BrokerOrderExecutor:
    """Submit/modify/cancel orders while preserving trade-level traceability."""

    def __init__(
        self,
        *,
        alpaca_client: Optional[AlpacaClient] = None,
        limit_offset_pct: float = 0.001,
        limit_timeout_seconds: float = 30.0,
    ) -> None:
        self.alpaca = alpaca_client or AlpacaClient()
        self.client = self.alpaca.client
        self.limit_offset_pct = float(limit_offset_pct)
        self.limit_timeout_seconds = float(limit_timeout_seconds)
        self.trade_registry: Dict[str, Dict[str, Any]] = {}

    def submit_order(self, signal: Any, retry_market: bool = True) -> ExecutionResult:
        """Default flow: limit entry, timeout cancel, optional market retry."""
        trade_id = self._new_trade_id(signal)
        symbol = str(getattr(signal, "symbol"))
        side = self._side_from_signal(signal)
        qty = self._qty_from_signal(signal)
        entry_price = float(getattr(signal, "entry_price"))
        if qty <= 0:
            return ExecutionResult(False, trade_id, reason="Invalid quantity", status="rejected")

        limit_price = self._limit_price(entry_price, side)
        req = LimitOrderRequest(
            symbol=symbol,
            qty=qty,
            side=side,
            type=OrderType.LIMIT,
            time_in_force=TimeInForce.DAY,
            limit_price=limit_price,
            client_order_id=f"{trade_id}-entry",
        )
        order = self.client.submit_order(req)
        order_id = str(order.id)
        self._register_trade(trade_id, signal, order_id, "limit_submitted")

        filled = self._await_fill(order_id, timeout_sec=self.limit_timeout_seconds)
        if filled is not None:
            return ExecutionResult(
                approved=True,
                trade_id=trade_id,
                order_id=order_id,
                filled_qty=float(getattr(filled, "filled_qty", qty) or qty),
                fill_price=self._safe_float(getattr(filled, "filled_avg_price", None), entry_price),
                status="filled",
            )

        self.cancel_order(order_id)
        if not retry_market:
            return ExecutionResult(False, trade_id, order_id=order_id, status="cancelled", reason="Limit timeout")

        mreq = MarketOrderRequest(
            symbol=symbol,
            qty=qty,
            side=side,
            type=OrderType.MARKET,
            time_in_force=TimeInForce.DAY,
            client_order_id=f"{trade_id}-retry-mkt",
        )
        mkt = self.client.submit_order(mreq)
        mkt_id = str(mkt.id)
        mfilled = self._await_fill(mkt_id, timeout_sec=20.0)
        if mfilled is None:
            return ExecutionResult(
                False,
                trade_id,
                order_id=mkt_id,
                status="pending",
                reason="Market retry submitted but not yet filled",
            )
        return ExecutionResult(
            approved=True,
            trade_id=trade_id,
            order_id=mkt_id,
            filled_qty=float(getattr(mfilled, "filled_qty", qty) or qty),
            fill_price=self._safe_float(getattr(mfilled, "filled_avg_price", None), entry_price),
            status="filled",
            metadata={"retried_at_market": True},
        )

    def submit_bracket_order(self, signal: Any) -> ExecutionResult:
        """Entry + stop + take-profit via Alpaca bracket order."""
        trade_id = self._new_trade_id(signal)
        symbol = str(getattr(signal, "symbol"))
        side = self._side_from_signal(signal)
        qty = self._qty_from_signal(signal)
        entry_price = float(getattr(signal, "entry_price"))
        stop = float(getattr(signal, "stop_loss"))
        take_profit = float(getattr(signal, "take_profit", 0.0) or 0.0)
        if take_profit <= 0.0:
            risk = abs(entry_price - stop)
            take_profit = entry_price + (2.0 * risk) if side == OrderSide.BUY else entry_price - (2.0 * risk)

        req = LimitOrderRequest(
            symbol=symbol,
            qty=qty,
            side=side,
            type=OrderType.LIMIT,
            time_in_force=TimeInForce.DAY,
            limit_price=self._limit_price(entry_price, side),
            order_class=OrderClass.BRACKET,
            stop_loss=StopLossRequest(stop_price=round(stop, 2)),
            take_profit=TakeProfitRequest(limit_price=round(take_profit, 2)),
            client_order_id=f"{trade_id}-bracket",
        )
        order = self.client.submit_order(req)
        order_id = str(order.id)
        self._register_trade(trade_id, signal, order_id, "bracket_submitted")
        return ExecutionResult(True, trade_id, order_id=order_id, status=str(getattr(order, "status", "accepted")))

    def modify_stop(self, symbol: str, new_stop: float) -> bool:
        """Tighten stop only (for long: increase, for short: decrease)."""
        pos = self._get_position(symbol)
        if pos is None:
            logger.warning("modify_stop skipped: no position for %s", symbol)
            return False
        side = "long" if float(pos.qty) > 0 else "short"
        qty = abs(float(pos.qty))
        existing = self._find_open_stop_order(symbol)
        if existing is None:
            logger.warning("modify_stop skipped: no open stop order for %s", symbol)
            return False
        current_stop = self._safe_float(getattr(existing, "stop_price", None), 0.0)
        should_tighten = (side == "long" and new_stop > current_stop) or (side == "short" and new_stop < current_stop)
        if not should_tighten:
            logger.info("modify_stop ignored (would widen) symbol=%s current=%.4f new=%.4f", symbol, current_stop, new_stop)
            return False

        self.cancel_order(str(existing.id))
        req = StopOrderRequest(
            symbol=symbol,
            qty=qty,
            side=OrderSide.SELL if side == "long" else OrderSide.BUY,
            time_in_force=TimeInForce.GTC,
            stop_price=round(float(new_stop), 2),
            client_order_id=f"tighten-{symbol}-{int(time.time())}",
        )
        self.client.submit_order(req)
        return True

    def cancel_order(self, order_id: str) -> bool:
        try:
            self.client.cancel_order_by_id(order_id)
            return True
        except Exception as exc:
            logger.error("cancel_order failed id=%s err=%s", order_id, exc)
            return False

    def close_position(self, symbol: str) -> bool:
        try:
            self.client.close_position(symbol)
            return True
        except Exception as exc:
            logger.error("close_position failed symbol=%s err=%s", symbol, exc)
            return False

    def close_all_positions(self) -> bool:
        try:
            self.client.close_all_positions(cancel_orders=True)
            return True
        except Exception as exc:
            logger.error("close_all_positions failed err=%s", exc)
            return False

    def _new_trade_id(self, signal: Any) -> str:
        ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
        symbol = str(getattr(signal, "symbol", "UNK"))
        return f"{symbol}-{ts}-{uuid.uuid4().hex[:8]}"

    def _register_trade(self, trade_id: str, signal: Any, order_id: str, status: str) -> None:
        self.trade_registry[trade_id] = {
            "trade_id": trade_id,
            "symbol": getattr(signal, "symbol", None),
            "signal": signal,
            "order_id": order_id,
            "status": status,
            "created_at": datetime.now(timezone.utc).isoformat(),
        }

    def _await_fill(self, order_id: str, timeout_sec: float) -> Optional[Any]:
        deadline = time.time() + float(timeout_sec)
        while time.time() < deadline:
            order = self.client.get_order_by_id(order_id)
            status = getattr(order, "status", None)
            if status == OrderStatus.FILLED:
                return order
            if status in {OrderStatus.CANCELED, OrderStatus.REJECTED, OrderStatus.EXPIRED}:
                return None
            time.sleep(0.5)
        return None

    def _get_position(self, symbol: str) -> Optional[Any]:
        try:
            return self.client.get_open_position(symbol)
        except Exception:
            return None

    def _find_open_stop_order(self, symbol: str) -> Optional[Any]:
        req = GetOrdersRequest(status="open", symbols=[symbol], nested=True)
        orders = self.client.get_orders(filter=req)
        for o in orders:
            if getattr(o, "type", None) in {OrderType.STOP, OrderType.STOP_LIMIT}:
                return o
        return None

    def _qty_from_signal(self, signal: Any) -> float:
        if getattr(signal, "qty", None) is not None:
            return float(signal.qty)
        if getattr(signal, "shares", None) is not None:
            return float(signal.shares)
        if getattr(signal, "notional", None) is not None:
            entry = float(getattr(signal, "entry_price"))
            if entry > 0:
                return round(float(signal.notional) / entry, 4)
        raise ValueError("Signal missing qty/shares/notional")

    def _side_from_signal(self, signal: Any) -> OrderSide:
        side = str(getattr(signal, "side", "")).lower()
        if not side:
            raw_direction = getattr(signal, "direction", "")
            side = str(getattr(raw_direction, "value", raw_direction)).lower()
        if side in {"buy", "long"}:
            return OrderSide.BUY
        if side in {"sell", "short"}:
            return OrderSide.SELL
        raise ValueError(f"Unsupported signal side/direction: {side}")

    def _limit_price(self, reference: float, side: OrderSide) -> float:
        mult = (1.0 + self.limit_offset_pct) if side == OrderSide.BUY else (1.0 - self.limit_offset_pct)
        return round(float(reference) * mult, 2)

    @staticmethod
    def _safe_float(value: Any, default: float) -> float:
        try:
            if value in (None, ""):
                return float(default)
            return float(value)
        except (TypeError, ValueError):
            return float(default)

