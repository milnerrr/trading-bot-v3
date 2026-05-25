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

import config
from broker.alpaca_client import AlpacaClient
from core.order_constraints import get_crypto_min_qty, round_crypto_qty

logger = logging.getLogger(__name__)


def _tif_entry_limit() -> TimeInForce:
    """Alpaca crypto orders do not support ``day``; use ``gtc`` for resting limits."""

    return TimeInForce.GTC if config.is_crypto_market() else TimeInForce.DAY


def _tif_entry_market() -> TimeInForce:
    """Alpaca crypto supports only ``gtc`` and ``ioc``; use ``ioc`` for immediate market."""

    return TimeInForce.IOC if config.is_crypto_market() else TimeInForce.DAY


def _is_fractional_qty(qty: float) -> bool:
    """True iff qty has a fractional component beyond float-noise.

    Alpaca treats a qty of `1.0` exactly as a whole-share order, but `1.5` or
    `0.5` must take the fractional-only code paths (market+DAY+SIMPLE, no GTC
    stops, no brackets).
    """

    try:
        q = float(qty)
    except (TypeError, ValueError):
        return False
    return abs(q - round(q)) > 1e-9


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
        # Soft-stop table for fractional positions. Alpaca does not accept GTC
        # stop orders or bracket orders on fractional qty, so we track stops in
        # this map and the caller (main._update_trailing_stops / on_bar) is
        # responsible for evaluating them against last trade price.
        # key = symbol, value = {"stop": float, "qty": float, "side": "long"/"short",
        #                        "entry_price": float, "trade_id": str,
        #                        "take_profit": Optional[float]}
        self.soft_stops: Dict[str, Dict[str, Any]] = {}

    def submit_order(self, signal: Any, retry_market: bool = True) -> ExecutionResult:
        """Default flow: limit entry, timeout cancel, optional market retry.

        Fractional-aware: if the resolved qty is fractional (or the signal is
        flagged ``fractional``), submit a simple market+DAY order and register a
        soft-stop instead of attaching a broker-side GTC stop. Alpaca rejects
        limit/bracket/GTC-stop combinations on fractional qty.

        Whole-share equities with a positive ``signal.take_profit`` are routed
        as **bracket orders** so the broker holds both stop and take-profit
        legs atomically. Whole-share with no TP, or all crypto orders, fall
        back to limit-entry plus a separate protective stop (and a separate
        TP limit when applicable on whole-share).

        Crypto (``ASSET_MARKET=crypto``): long-only — short entries are rejected here
        and in :class:`RiskManager`. Market entries use ``ioc`` and limits ``gtc`` per Alpaca
        crypto TIF rules (``day`` is not accepted). Alpaca crypto does not
        support broker-side stop or bracket orders today, so crypto positions
        always rely on the bot-side soft-stop / soft-tp evaluator.
        """
        trade_id = self._new_trade_id(signal)
        if self._crypto_short_blocked(signal):
            return ExecutionResult(
                False,
                trade_id,
                reason="Crypto long-only: short entries disabled",
                status="rejected",
            )
        symbol = str(getattr(signal, "symbol"))
        side = self._side_from_signal(signal)
        try:
            qty = self._qty_from_signal(signal)
        except ValueError as exc:
            logger.error("submit_order rejected: %s", exc)
            return ExecutionResult(False, trade_id, reason=str(exc), status="rejected")
        entry_price = float(getattr(signal, "entry_price"))
        if config.is_crypto_market():
            qty_precision = int(getattr(config.RISK, "crypto_qty_precision", 9))
            qty = round_crypto_qty(qty, qty_precision)
            min_qty, min_notional_usd, _min_trade_increment = get_crypto_min_qty(symbol, entry_price, config)
            if qty <= 0.0:
                return ExecutionResult(
                    False,
                    trade_id,
                    reason="Quantity rounded to zero after precision",
                    status="rejected",
                )
            if float(qty) < float(min_qty):
                return ExecutionResult(
                    False,
                    trade_id,
                    reason=f"Position below crypto min quantity ({qty:.9f} < {min_qty:.9f})",
                    status="rejected",
                )
            notional_raw = getattr(signal, "notional", None)
            if notional_raw is not None and float(notional_raw) < float(min_notional_usd):
                return ExecutionResult(
                    False,
                    trade_id,
                    reason=(
                        "Proposed notional below crypto minimum "
                        f"(${float(notional_raw):.2f} < ${float(min_notional_usd):.2f})"
                    ),
                    status="rejected",
                )
        if qty <= 0:
            return ExecutionResult(False, trade_id, reason="Invalid quantity", status="rejected")

        # Route fractional intents through the market-only path. Honour the
        # explicit ``fractional`` flag stamped by RiskManager when present so
        # tiny whole-number qty (e.g. 1.0) sized from a fractional-mode account
        # still uses the same simple-order path.
        fractional_flag = bool(getattr(signal, "fractional", False))
        if fractional_flag or _is_fractional_qty(qty):
            return self._submit_fractional_market(
                signal=signal,
                trade_id=trade_id,
                symbol=symbol,
                side=side,
                qty=qty,
                entry_price=entry_price,
            )

        # Whole-share equities with a positive TP route through a bracket
        # order so the broker manages stop + take-profit atomically.
        tp_raw = getattr(signal, "take_profit", None)
        try:
            tp_val = float(tp_raw) if tp_raw not in (None, "", 0, 0.0) else 0.0
        except (TypeError, ValueError):
            tp_val = 0.0
        if (not config.is_crypto_market()) and tp_val > 0.0:
            return self.submit_bracket_order(signal)

        limit_price = self._limit_price(entry_price, side)
        req = LimitOrderRequest(
            symbol=symbol,
            qty=qty,
            side=side,
            type=OrderType.LIMIT,
            time_in_force=_tif_entry_limit(),
            limit_price=limit_price,
            client_order_id=f"{trade_id}-entry",
        )
        order = self.client.submit_order(req)
        order_id = str(order.id)
        self._register_trade(trade_id, signal, order_id, "limit_submitted")

        filled = self._await_fill(order_id, timeout_sec=self.limit_timeout_seconds)
        if filled is not None:
            fq = float(getattr(filled, "filled_qty", qty) or qty)
            er = ExecutionResult(
                approved=True,
                trade_id=trade_id,
                order_id=order_id,
                filled_qty=fq,
                fill_price=self._safe_float(getattr(filled, "filled_avg_price", None), entry_price),
                status="filled",
            )
            self._ensure_protective_stop(signal, fq)
            self._ensure_protective_take_profit(signal, fq)
            return er

        self.cancel_order(order_id)
        self._update_trade_status(trade_id, "cancelled_limit_timeout")
        if not retry_market:
            return ExecutionResult(False, trade_id, order_id=order_id, status="cancelled", reason="Limit timeout")

        mreq = MarketOrderRequest(
            symbol=symbol,
            qty=qty,
            side=side,
            type=OrderType.MARKET,
            time_in_force=_tif_entry_market(),
            client_order_id=f"{trade_id}-retry-mkt",
        )
        mkt = self.client.submit_order(mreq)
        mkt_id = str(mkt.id)
        self._register_trade(trade_id, signal, mkt_id, "market_retry_submitted")
        mfilled = self._await_fill(mkt_id, timeout_sec=20.0)
        if mfilled is None:
            return ExecutionResult(
                False,
                trade_id,
                order_id=mkt_id,
                status="pending",
                reason="Market retry submitted but not yet filled",
            )
        mfq = float(getattr(mfilled, "filled_qty", qty) or qty)
        er = ExecutionResult(
            approved=True,
            trade_id=trade_id,
            order_id=mkt_id,
            filled_qty=mfq,
            fill_price=self._safe_float(getattr(mfilled, "filled_avg_price", None), entry_price),
            status="filled",
            metadata={"retried_at_market": True},
        )
        self._ensure_protective_stop(signal, mfq)
        self._ensure_protective_take_profit(signal, mfq)
        return er

    def _submit_fractional_market(
        self,
        *,
        signal: Any,
        trade_id: str,
        symbol: str,
        side: OrderSide,
        qty: float,
        entry_price: float,
    ) -> ExecutionResult:
        """Submit a simple market order for fractional qty; register soft stop on fill.

        Equities: ``day`` TIF on market (Alpaca fractional constraint).
        Crypto: ``ioc`` TIF (``day`` is rejected for crypto).

        Alpaca constraints (May 2026 API, equities):
        - Fractional shares: only ``MARKET`` or ``LIMIT`` type, ``DAY`` TIF, ``SIMPLE`` class.
        - Notional orders: only market+DAY+SIMPLE.
        - No bracket / OCO / OTO. No GTC stops on fractional positions.
        We track stops in :attr:`soft_stops`.
        """
        notional = getattr(signal, "notional", None)
        client_order_id = f"{trade_id}-frac-mkt"
        if (
            side == OrderSide.BUY
            and (notional is not None)
            and float(notional) > 0
            and not getattr(signal, "force_qty", False)
        ):
            req = MarketOrderRequest(
                symbol=symbol,
                notional=round(float(notional), 2),
                side=side,
                type=OrderType.MARKET,
                time_in_force=_tif_entry_market(),
                client_order_id=client_order_id,
            )
        else:
            qty_precision = int(getattr(config.RISK, "crypto_qty_precision", 9))
            req = MarketOrderRequest(
                symbol=symbol,
                qty=round_crypto_qty(float(qty), qty_precision),
                side=side,
                type=OrderType.MARKET,
                time_in_force=_tif_entry_market(),
                client_order_id=client_order_id,
            )
        order = self.client.submit_order(req)
        order_id = str(order.id)
        self._register_trade(trade_id, signal, order_id, "fractional_market_submitted")
        filled = self._await_fill(order_id, timeout_sec=20.0)
        if filled is None:
            # Submitted; not yet confirmed filled. Register a tentative soft stop
            # so the bar-update loop can act on next reconciliation.
            self._register_soft_stop(signal, filled_qty=qty, entry_price=entry_price, trade_id=trade_id)
            return ExecutionResult(
                False,
                trade_id,
                order_id=order_id,
                status="pending",
                reason="Fractional market submitted but not yet filled",
            )
        fq = float(getattr(filled, "filled_qty", qty) or qty)
        fill_price = self._safe_float(getattr(filled, "filled_avg_price", None), entry_price)
        self._register_soft_stop(signal, filled_qty=fq, entry_price=fill_price, trade_id=trade_id)
        return ExecutionResult(
            approved=True,
            trade_id=trade_id,
            order_id=order_id,
            filled_qty=fq,
            fill_price=fill_price,
            status="filled",
            metadata={"fractional": True, "soft_stop_registered": symbol in self.soft_stops},
        )

    def _register_soft_stop(
        self,
        signal: Any,
        *,
        filled_qty: float,
        entry_price: float,
        trade_id: str,
    ) -> None:
        symbol = str(getattr(signal, "symbol", ""))
        if not symbol:
            return
        stop = float(getattr(signal, "stop_loss", 0.0) or 0.0)
        if stop <= 0.0:
            logger.warning("soft_stop skipped: invalid stop_loss symbol=%s", symbol)
            return
        side_raw = str(getattr(signal, "direction", ""))
        side_str = getattr(getattr(signal, "direction", None), "value", side_raw)
        side = "long" if str(side_str).upper() in {"LONG", "BUY"} else "short"
        tp_raw = getattr(signal, "take_profit", None)
        try:
            tp_val = float(tp_raw) if tp_raw not in (None, "", 0, 0.0) else None
        except (TypeError, ValueError):
            tp_val = None
        self.soft_stops[symbol] = {
            "stop": float(stop),
            "qty": float(filled_qty),
            "side": side,
            "entry_price": float(entry_price),
            "trade_id": trade_id,
            "take_profit": tp_val,
        }
        logger.info(
            "soft_stop registered symbol=%s stop=%.4f tp=%s qty=%.6f side=%s",
            symbol,
            float(stop),
            (f"{tp_val:.4f}" if tp_val is not None else "off"),
            float(filled_qty),
            side,
        )

    def evaluate_soft_stops(self, last_prices: Dict[str, float]) -> Dict[str, str]:
        """Close fractional positions whose soft-stop OR soft take-profit was breached.

        Caller passes a {symbol: last_trade_price} map (typically from the
        live bar or quote cache). Returns {symbol: outcome} where outcome is
        ``"closed_stop"``, ``"closed_tp"``, ``"miss"``, or ``"close_failed"``.

        For backward-compatibility, ``"closed"`` is still accepted in tests
        treating any close outcome the same — this method now uses more
        specific labels so the monitoring layer can distinguish stop vs target
        exits.
        """
        results: Dict[str, str] = {}
        for symbol, entry in list(self.soft_stops.items()):
            px = last_prices.get(symbol)
            if px is None:
                continue
            stop = float(entry["stop"])
            side = entry["side"]
            tp_raw = entry.get("take_profit")
            tp_val: Optional[float]
            try:
                tp_val = float(tp_raw) if tp_raw not in (None, "", 0, 0.0) else None
            except (TypeError, ValueError):
                tp_val = None
            stop_breached = (side == "long" and float(px) <= stop) or (
                side == "short" and float(px) >= stop
            )
            tp_breached = False
            if tp_val is not None:
                tp_breached = (side == "long" and float(px) >= tp_val) or (
                    side == "short" and float(px) <= tp_val
                )
            if not stop_breached and not tp_breached:
                results[symbol] = "miss"
                continue
            ok = self.close_position(symbol)
            if ok:
                self.soft_stops.pop(symbol, None)
                if tp_breached and not stop_breached:
                    results[symbol] = "closed_tp"
                    logger.info(
                        "soft_tp triggered symbol=%s price=%.4f tp=%.4f",
                        symbol, float(px), float(tp_val if tp_val is not None else 0.0),
                    )
                else:
                    results[symbol] = "closed_stop"
                    logger.warning(
                        "soft_stop triggered symbol=%s price=%.4f stop=%.4f",
                        symbol, float(px), stop,
                    )
            else:
                results[symbol] = "close_failed"
        return results

    def update_soft_stop(self, symbol: str, new_stop: float) -> bool:
        """Tighten an existing soft stop (mirror of :meth:`modify_stop` semantics)."""
        entry = self.soft_stops.get(symbol)
        if entry is None:
            return False
        side = entry["side"]
        current = float(entry["stop"])
        should_tighten = (side == "long" and new_stop > current) or (
            side == "short" and new_stop < current
        )
        if not should_tighten:
            return False
        entry["stop"] = float(new_stop)
        logger.info("soft_stop tightened symbol=%s old=%.4f new=%.4f", symbol, current, float(new_stop))
        return True

    def submit_bracket_order(self, signal: Any) -> ExecutionResult:
        """Entry + protective stop; optional take-profit only when set on the signal (regime exits otherwise)."""
        trade_id = self._new_trade_id(signal)
        if self._crypto_short_blocked(signal):
            return ExecutionResult(
                False,
                trade_id,
                reason="Crypto long-only: short entries disabled",
                status="rejected",
            )
        symbol = str(getattr(signal, "symbol"))
        side = self._side_from_signal(signal)
        try:
            qty = self._qty_from_signal(signal)
        except ValueError as exc:
            return ExecutionResult(False, trade_id, reason=str(exc), status="rejected")
        # Brackets are not supported on fractional shares; fall back to
        # market+soft-stop. This makes the call site safe for callers that don't
        # yet branch on fractional.
        if bool(getattr(signal, "fractional", False)) or _is_fractional_qty(qty):
            return self._submit_fractional_market(
                signal=signal,
                trade_id=trade_id,
                symbol=symbol,
                side=side,
                qty=qty,
                entry_price=float(getattr(signal, "entry_price")),
            )
        entry_price = float(getattr(signal, "entry_price"))
        stop = float(getattr(signal, "stop_loss"))
        raw_tp = getattr(signal, "take_profit", None)
        take_profit_f = float(raw_tp) if raw_tp not in (None, "", 0, 0.0) else 0.0
        if take_profit_f > 0.0:
            req = LimitOrderRequest(
                symbol=symbol,
                qty=qty,
                side=side,
                type=OrderType.LIMIT,
                time_in_force=_tif_entry_limit(),
                limit_price=self._limit_price(entry_price, side),
                order_class=OrderClass.BRACKET,
                stop_loss=StopLossRequest(stop_price=round(stop, 2)),
                take_profit=TakeProfitRequest(limit_price=round(take_profit_f, 2)),
                client_order_id=f"{trade_id}-bracket",
            )
        else:
            # No TP: avoid implicit R-multiple bracket geometry.
            # Use a limit entry then GTC stop, same as :meth:`submit_order`.
            req = LimitOrderRequest(
                symbol=symbol,
                qty=qty,
                side=side,
                type=OrderType.LIMIT,
                time_in_force=_tif_entry_limit(),
                limit_price=self._limit_price(entry_price, side),
                client_order_id=f"{trade_id}-bracket-entry",
            )
        order = self.client.submit_order(req)
        order_id = str(order.id)
        self._register_trade(trade_id, signal, order_id, "bracket_submitted")
        # Wait for the entry leg to fill so we can return filled_qty / fill_price
        # to callers and so journal/position-state writers in main.py have the
        # data they need. If it doesn't fill in the limit window, return the
        # accepted bracket so the WS reconcile loop can pick up later fills.
        filled = self._await_fill(order_id, timeout_sec=self.limit_timeout_seconds)
        if filled is not None:
            fq = float(getattr(filled, "filled_qty", qty) or qty)
            fp = self._safe_float(getattr(filled, "filled_avg_price", None), entry_price)
            if take_profit_f <= 0.0:
                # No TP on the bracket — self-heal protective stop as before.
                self._ensure_protective_stop(signal, fq)
            return ExecutionResult(
                approved=True,
                trade_id=trade_id,
                order_id=order_id,
                filled_qty=fq,
                fill_price=fp,
                status="filled",
                metadata={"bracket": True, "tp_attached": take_profit_f > 0.0},
            )
        return ExecutionResult(
            approved=True,
            trade_id=trade_id,
            order_id=order_id,
            status=str(getattr(order, "status", "accepted")),
            metadata={"bracket": True, "tp_attached": take_profit_f > 0.0},
        )

    def _ensure_protective_stop(self, signal: Any, filled_qty: float) -> None:
        """Place a standalone GTC stop if the account has a position but no open stop (P0-2).

        Skipped for fractional positions — Alpaca rejects stop orders on
        fractional qty / GTC TIF. Those use the bot-managed soft-stop table.

        Crypto positions also skip — Alpaca crypto does not accept
        broker-side stops; the soft-stop evaluator handles them.
        """
        symbol = str(getattr(signal, "symbol", ""))
        if not symbol:
            return
        if config.is_crypto_market():
            self._register_soft_stop(
                signal,
                filled_qty=float(filled_qty),
                entry_price=float(getattr(signal, "entry_price", 0.0) or 0.0),
                trade_id=f"sync-{symbol}",
            )
            return
        if bool(getattr(signal, "fractional", False)) or _is_fractional_qty(filled_qty):
            # Soft stop will have been registered by _submit_fractional_market.
            return
        if self._find_open_stop_order(symbol) is not None:
            return
        pos = self._get_position(symbol)
        if pos is None:
            return
        q = float(pos.qty)
        if abs(q) < 1e-9:
            return
        if _is_fractional_qty(q):
            # Position is fractional on the broker side — cannot resting-stop it.
            return
        stop = float(getattr(signal, "stop_loss", 0.0) or 0.0)
        if stop <= 0.0:
            logger.warning("protective stop skipped: invalid stop_loss symbol=%s", symbol)
            return
        side_is_long = q > 0.0
        qty_stop = abs(float(filled_qty)) if filled_qty and float(filled_qty) > 0 else abs(q)
        oe_side = OrderSide.SELL if side_is_long else OrderSide.BUY
        try:
            self.client.submit_order(
                StopOrderRequest(
                    symbol=symbol,
                    qty=qty_stop,
                    side=oe_side,
                    time_in_force=TimeInForce.GTC,
                    stop_price=round(stop, 2),
                    client_order_id=f"prot-stop-{symbol}-{int(time.time())}",
                )
            )
            logger.info("Placed protective GTC stop symbol=%s qty=%.4f stop=%.4f", symbol, qty_stop, stop)
        except Exception as exc:
            logger.error("protective stop submit failed symbol=%s err=%s", symbol, exc)

    def _ensure_protective_take_profit(self, signal: Any, filled_qty: float) -> None:
        """Place a standalone GTC limit (take-profit) if the account has a position and no open TP.

        Skipped for fractional and crypto positions — those rely on the
        bot-side soft TP managed alongside the soft stop.
        """
        symbol = str(getattr(signal, "symbol", ""))
        if not symbol:
            return
        tp_raw = getattr(signal, "take_profit", None)
        try:
            tp_val = float(tp_raw) if tp_raw not in (None, "", 0, 0.0) else 0.0
        except (TypeError, ValueError):
            tp_val = 0.0
        if tp_val <= 0.0:
            return
        if config.is_crypto_market():
            return  # crypto routes through soft-stop / soft-tp
        if bool(getattr(signal, "fractional", False)) or _is_fractional_qty(filled_qty):
            return
        # Don't add a standalone TP if a bracket already covers it.
        if self._find_open_take_profit_order(symbol) is not None:
            return
        pos = self._get_position(symbol)
        if pos is None:
            return
        q = float(pos.qty)
        if abs(q) < 1e-9 or _is_fractional_qty(q):
            return
        side_is_long = q > 0.0
        qty_tp = abs(float(filled_qty)) if filled_qty and float(filled_qty) > 0 else abs(q)
        oe_side = OrderSide.SELL if side_is_long else OrderSide.BUY
        try:
            self.client.submit_order(
                LimitOrderRequest(
                    symbol=symbol,
                    qty=qty_tp,
                    side=oe_side,
                    type=OrderType.LIMIT,
                    time_in_force=TimeInForce.GTC,
                    limit_price=round(tp_val, 2),
                    client_order_id=f"prot-tp-{symbol}-{int(time.time())}",
                )
            )
            logger.info(
                "Placed protective GTC take-profit symbol=%s qty=%.4f tp=%.4f",
                symbol, qty_tp, tp_val,
            )
        except Exception as exc:
            logger.error("protective take-profit submit failed symbol=%s err=%s", symbol, exc)

    def modify_stop(self, symbol: str, new_stop: float) -> bool:
        """Tighten stop only (for long: increase, for short: decrease).

        P0-3 self-heal: if there is a real broker position with no open stop
        order, this method now **places** a protective stop at ``new_stop``
        rather than silently returning False. This recovers from restarts and
        any path that bypassed ``_ensure_protective_stop``.

        For fractional positions (broker side qty is fractional, or symbol has a
        soft-stop entry), the tightening is applied to :attr:`soft_stops` instead
        of submitting a Stop GTC order. Crypto routes through the soft-stop path.
        """
        # Fractional / soft-stop path first
        if symbol in self.soft_stops:
            return self.update_soft_stop(symbol, float(new_stop))
        if config.is_crypto_market():
            self.soft_stops.setdefault(symbol, {
                "stop": float(new_stop),
                "qty": 0.0,
                "side": "long",
                "entry_price": 0.0,
                "trade_id": f"sync-{symbol}",
                "take_profit": None,
            })
            return self.update_soft_stop(symbol, float(new_stop))
        pos = self._get_position(symbol)
        if pos is None:
            logger.warning("modify_stop skipped: no position for %s", symbol)
            return False
        side = "long" if float(pos.qty) > 0 else "short"
        qty = abs(float(pos.qty))
        if _is_fractional_qty(qty):
            logger.info("modify_stop: position is fractional symbol=%s; using soft stop", symbol)
            self.soft_stops.setdefault(symbol, {
                "stop": float(new_stop),
                "qty": qty,
                "side": side,
                "entry_price": 0.0,
                "trade_id": f"sync-{symbol}",
                "take_profit": None,
            })["stop"] = float(new_stop)
            return True
        existing = self._find_open_stop_order(symbol)
        if existing is None:
            # P0-3 self-heal: there is a real whole-share position but no
            # protective stop on file. Place one at the requested level.
            new_stop_f = float(new_stop)
            if new_stop_f <= 0.0:
                logger.warning("modify_stop self-heal skipped: invalid new_stop for %s", symbol)
                return False
            try:
                self.client.submit_order(
                    StopOrderRequest(
                        symbol=symbol,
                        qty=qty,
                        side=OrderSide.SELL if side == "long" else OrderSide.BUY,
                        time_in_force=TimeInForce.GTC,
                        stop_price=round(new_stop_f, 2),
                        client_order_id=f"heal-stop-{symbol}-{int(time.time())}",
                    )
                )
                logger.warning(
                    "modify_stop self-heal: placed missing protective stop symbol=%s qty=%.4f stop=%.4f",
                    symbol, qty, new_stop_f,
                )
                return True
            except Exception as exc:
                logger.error("modify_stop self-heal failed symbol=%s err=%s", symbol, exc)
                return False
        current_stop = self._safe_float(getattr(existing, "stop_price", None), 0.0)
        should_tighten = (side == "long" and new_stop > current_stop) or (side == "short" and new_stop < current_stop)
        if not should_tighten:
            logger.info(
                "modify_stop ignored (would widen) symbol=%s current=%.4f new=%.4f",
                symbol,
                current_stop,
                new_stop,
            )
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
            self.soft_stops.pop(symbol, None)
            return True
        except Exception as exc:
            logger.error("close_position failed symbol=%s err=%s", symbol, exc)
            return False

    def close_all_positions(self) -> bool:
        try:
            self.client.close_all_positions(cancel_orders=True)
            self.soft_stops.clear()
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

    def trade_id_for_order(self, order_id: str) -> Optional[str]:
        """Reverse-lookup: which trade_id owns this Alpaca order_id?"""
        if not order_id:
            return None
        for tid, rec in self.trade_registry.items():
            if str(rec.get("order_id") or "") == str(order_id):
                return tid
        return None

    def mark_order_event(self, order_id: str, event: str) -> Optional[str]:
        """Update the trade registry from a websocket trade-update event.

        Returns the trade_id touched (or ``None`` if no match).
        """
        tid = self.trade_id_for_order(order_id)
        if tid is None:
            return None
        rec = self.trade_registry[tid]
        rec["status"] = str(event)
        rec["updated_at"] = datetime.now(timezone.utc).isoformat()
        return tid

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
            # Bracket / OTO legs surface stop as a child order.
            for leg in (getattr(o, "legs", None) or []):
                if getattr(leg, "type", None) in {OrderType.STOP, OrderType.STOP_LIMIT}:
                    return leg
        return None

    def _find_open_take_profit_order(self, symbol: str) -> Optional[Any]:
        """Find an open take-profit (limit, exit-side) order, including bracket legs."""
        try:
            pos = self._get_position(symbol)
        except Exception:
            pos = None
        pos_is_long: Optional[bool]
        if pos is not None:
            pos_is_long = float(getattr(pos, "qty", 0.0)) > 0.0
        else:
            pos_is_long = None
        req = GetOrdersRequest(status="open", symbols=[symbol], nested=True)
        orders = self.client.get_orders(filter=req)

        def _is_tp(o: Any) -> bool:
            t = getattr(o, "type", None)
            if t != OrderType.LIMIT:
                return False
            s = getattr(o, "side", None)
            if pos_is_long is True and s != OrderSide.SELL:
                return False
            if pos_is_long is False and s != OrderSide.BUY:
                return False
            return True

        for o in orders:
            if _is_tp(o):
                return o
            for leg in (getattr(o, "legs", None) or []):
                if _is_tp(leg):
                    return leg
        return None

    def _update_trade_status(self, trade_id: str, status: str) -> None:
        rec = self.trade_registry.get(trade_id)
        if rec is None:
            return
        rec["status"] = status
        rec["updated_at"] = datetime.now(timezone.utc).isoformat()

    def _qty_from_signal(self, signal: Any) -> float:
        """Resolve order qty from signal, supporting fractional precision.

        Preference: signal.qty -> signal.shares -> derive from notional/entry_price.
        Whole-share rounding is NOT applied here — sizing has already been done
        in :class:`RiskManager`. Avoids the prior uncaught ValueError that broke
        the live path.
        """
        qty_raw = getattr(signal, "qty", None)
        if qty_raw is not None:
            return float(qty_raw)
        shares_raw = getattr(signal, "shares", None)
        if shares_raw is not None:
            return float(shares_raw)
        notional_raw = getattr(signal, "notional", None)
        if notional_raw is not None:
            entry = float(getattr(signal, "entry_price", 0.0) or 0.0)
            if entry > 0:
                # Floor to configured precision to avoid exceeding risk via rounding up.
                qty_precision = int(getattr(config.RISK, "crypto_qty_precision", 9))
                if config.is_crypto_market():
                    return round_crypto_qty(float(notional_raw) / entry, qty_precision)
                return round(float(notional_raw) / entry, qty_precision)
        raise ValueError("Signal missing qty/shares/notional")

    @staticmethod
    def _crypto_short_blocked(signal: Any) -> bool:
        if not config.is_crypto_market():
            return False
        raw = getattr(signal, "direction", "")
        d = str(getattr(raw, "value", raw) if raw is not None else "").upper()
        return d == "SHORT"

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
