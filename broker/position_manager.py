"""Position tracking with Alpaca trade-update websocket integration."""

from __future__ import annotations

import logging
import threading
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, Optional

from alpaca.trading.stream import TradingStream

from broker.alpaca_client import AlpacaClient
from logger import TradeLogger
from notifier import Notifier
from risk_manager import CircuitBreaker, PortfolioState, PositionState

logger = logging.getLogger(__name__)


class _NullExecutorRegistry:
    """Stand-in when no executor is supplied so cancel/reject hooks are safe."""

    def mark_order_event(self, _order_id: str, _event: str) -> Optional[str]:
        return None


@dataclass
class TrackedPosition:
    symbol: str
    qty: float
    entry_price: float
    entry_time: datetime
    current_price: float
    unrealized_pnl: float
    stop_level: float
    regime_at_entry: str = "unknown"
    current_regime: str = "unknown"
    side: str = "long"
    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def holding_period_seconds(self) -> float:
        return max((datetime.now(timezone.utc) - self.entry_time).total_seconds(), 0.0)


class BrokerPositionManager:
    """Maintains local position state and reconciles with Alpaca positions."""

    def __init__(
        self,
        *,
        alpaca_client: Optional[AlpacaClient] = None,
        circuit_breaker: Optional[CircuitBreaker] = None,
        notifier: Optional[Notifier] = None,
        trade_logger: Optional[TradeLogger] = None,
        order_executor: Optional[Any] = None,
        monitoring_logger: Optional[Any] = None,
    ) -> None:
        self.alpaca = alpaca_client or AlpacaClient()
        self.client = self.alpaca.client
        self.circuit_breaker = circuit_breaker or CircuitBreaker()
        self.notifier = notifier
        self.trade_logger = trade_logger
        # Optional collaborators for P1-6 cancel/reject observability.
        self.order_executor = order_executor or _NullExecutorRegistry()
        self.monitoring_logger = monitoring_logger
        self.positions: Dict[str, TrackedPosition] = {}
        self._ws_thread: Optional[threading.Thread] = None
        self._stream: Optional[TradingStream] = None
        self.sync_on_startup()

    def _replace_positions_from_broker(self) -> int:
        """Overwrite local cache from ``GET /v2/positions`` (source of truth)."""
        self.positions.clear()
        for p in self.alpaca.get_positions():
            symbol = str(p.symbol)
            qty = abs(float(p.qty))
            entry = float(p.avg_entry_price)
            current = float(getattr(p, "current_price", entry) or entry)
            self.positions[symbol] = TrackedPosition(
                symbol=symbol,
                qty=qty,
                entry_price=entry,
                entry_time=datetime.now(timezone.utc),
                current_price=current,
                unrealized_pnl=float(getattr(p, "unrealized_pl", 0.0)),
                stop_level=0.0,
                side="long" if float(p.qty) > 0 else "short",
            )
        return len(self.positions)

    def sync_on_startup(self) -> None:
        """Reconcile tracked positions with broker state at launch."""
        n = self._replace_positions_from_broker()
        logger.info("position_sync_complete tracked=%d", n)

    def reconcile_from_broker(self, *, log: bool = True) -> None:
        """Refresh local positions from REST (fills may not arrive on trade WS)."""
        n = self._replace_positions_from_broker()
        if log:
            logger.info("position_reconcile_from_broker tracked=%d", n)

    def start_trade_updates(self) -> None:
        """Subscribe to websocket trade updates (fills/cancels/replacements)."""
        if self._ws_thread and self._ws_thread.is_alive():
            return

        self._stream = TradingStream(
            api_key=self.alpaca.api_key,
            secret_key=self.alpaca.api_secret,
            paper=self.alpaca.paper_trading,
        )
        self._stream.subscribe_trade_updates(self._on_trade_update)
        self._ws_thread = threading.Thread(target=self._run_stream, daemon=True, name="alpaca-trade-stream")
        self._ws_thread.start()
        logger.info("trade_update_stream_started")

    def stop_trade_updates(self) -> None:
        if self._stream is None:
            return
        try:
            self._stream.stop()
        except Exception as exc:
            logger.warning("trade_update_stream_stop_failed err=%s", exc)

    async def _on_trade_update(self, data: Any) -> None:
        event = str(getattr(data, "event", "")).lower()
        order = getattr(data, "order", None)
        symbol = str(getattr(order, "symbol", "") or "")
        if not symbol:
            return

        if event in {"fill", "partial_fill"}:
            self._handle_fill(data)
        elif event in {"canceled", "cancelled", "rejected", "expired"}:
            self._handle_terminal_non_fill(data, event)

    def _handle_terminal_non_fill(self, data: Any, event: str) -> None:
        """P1-6: surface cancels/rejects/expirations instead of swallowing them.

        Updates the executor's trade_registry, writes a monitoring alert, and
        notifies Discord on rejections (which usually signal account state
        problems we want a human to see quickly). Cancels are alert-only.
        """
        order = getattr(data, "order", None)
        symbol = str(getattr(order, "symbol", "") or "")
        order_id = str(getattr(order, "id", "") or "")
        reason = str(getattr(data, "reason", None) or getattr(order, "reject_reason", None) or "")
        tid: Optional[str] = None
        try:
            tid = self.order_executor.mark_order_event(order_id, event)
        except Exception as exc:
            logger.warning("mark_order_event failed order_id=%s err=%s", order_id, exc)
        logger.warning(
            "trade_update event=%s symbol=%s order_id=%s trade_id=%s reason=%s",
            event, symbol, order_id, tid, reason or "n/a",
        )
        if self.monitoring_logger is not None:
            try:
                from monitoring.logger import MonitoringContext  # local import — optional dep
                ctx = MonitoringContext(regime="unknown", probability=0.0, equity=0.0, positions=0, daily_pnl=0.0)
                self.monitoring_logger.log_alert(
                    f"order_{event}",
                    ctx,
                    event_payload={
                        "symbol": symbol,
                        "order_id": order_id,
                        "trade_id": tid,
                        "reason": reason,
                    },
                )
            except Exception as exc:
                logger.warning("monitoring_logger.log_alert failed err=%s", exc)
        # Mirror to the trade journal so audits show the order didn't go through.
        if self.trade_logger is not None:
            try:
                row = self.trade_logger.get_open_trade_by_order_id(order_id)
                if row:
                    self.trade_logger.update_status(int(row["id"]), event)
            except Exception as exc:
                logger.warning("trade_logger.update_status failed err=%s", exc)
        # Notify on rejections — these are usually actionable for the operator.
        if event == "rejected" and self.notifier is not None:
            try:
                self.notifier.notify_kill_switch(
                    f"Order rejected symbol={symbol} reason={reason or 'unspecified'}",
                    daily_pnl=0.0,
                )
            except Exception as exc:
                logger.warning("notify_kill_switch (rejection) failed err=%s", exc)

    def _notify_closed(self, symbol: str, exit_price: float, realized_pnl: float, reason: str = "fill") -> None:
        if self.notifier is not None:
            try:
                self.notifier.notify_exit(symbol, realized_pnl, reason)
            except Exception as exc:
                logger.warning("discord_exit_notify_failed symbol=%s err=%s", symbol, exc)
        if self.trade_logger is not None:
            try:
                open_trade = self.trade_logger.get_open_trade_by_symbol(symbol)
                if open_trade:
                    self.trade_logger.log_exit(
                        trade_id=int(open_trade["id"]),
                        exit_price=float(exit_price),
                        pnl=float(realized_pnl),
                        is_day_trade=True,
                        status="closed",
                    )
            except Exception as exc:
                logger.warning("trade_log_exit_failed symbol=%s err=%s", symbol, exc)

    def _handle_fill(self, data: Any) -> None:
        order = getattr(data, "order", None)
        symbol = str(getattr(order, "symbol", ""))
        side = str(getattr(order, "side", "buy")).lower()
        fill_qty = self._safe_float(getattr(data, "qty", None), self._safe_float(getattr(order, "qty", None), 0.0))
        fill_price = self._safe_float(
            getattr(data, "price", None),
            self._safe_float(getattr(order, "filled_avg_price", None),
                             self._safe_float(getattr(order, "limit_price", None), 0.0)),
        )
        regime_now = str(getattr(order, "client_order_id", "unknown"))

        if side == "buy":
            cur = self.positions.get(symbol)
            fq = float(fill_qty)
            if cur is None:
                self.positions[symbol] = TrackedPosition(
                    symbol=symbol,
                    qty=fq,
                    entry_price=fill_price,
                    entry_time=datetime.now(timezone.utc),
                    current_price=fill_price,
                    unrealized_pnl=0.0,
                    stop_level=0.0,
                    regime_at_entry=regime_now,
                    current_regime=regime_now,
                    side="long",
                )
            elif cur.side == "short":
                prev_qty = float(cur.qty)
                new_qty = max(prev_qty - fq, 0.0)
                closed_qty = prev_qty - new_qty
                cur.qty = new_qty
                cur.current_price = fill_price
                cur.unrealized_pnl = (cur.entry_price - fill_price) * new_qty if new_qty > 0 else 0.0
                cur.current_regime = regime_now
                if new_qty <= 0.0:
                    realized = (cur.entry_price - fill_price) * closed_qty
                    self.positions.pop(symbol, None)
                    self._notify_closed(symbol, fill_price, realized, "fill")
            else:
                new_qty = cur.qty + fq
                if new_qty > 0:
                    cur.entry_price = ((cur.entry_price * cur.qty) + (fill_price * fq)) / new_qty
                cur.qty = new_qty
                cur.current_price = fill_price
                cur.current_regime = regime_now
        else:
            cur = self.positions.get(symbol)
            if cur is None:
                return
            prev_qty = float(cur.qty)
            fq = float(fill_qty)
            if cur.side == "long":
                new_qty = max(prev_qty - fq, 0.0)
                closed_qty = prev_qty - new_qty
                cur.qty = new_qty
                cur.current_price = fill_price
                cur.unrealized_pnl = (fill_price - cur.entry_price) * new_qty
                cur.current_regime = regime_now
                if new_qty <= 0.0:
                    realized = (fill_price - cur.entry_price) * closed_qty
                    self.positions.pop(symbol, None)
                    self._notify_closed(symbol, fill_price, realized, "fill")
            else:
                cur.qty = max(cur.qty - fq, 0.0)
                cur.current_price = fill_price
                cur.unrealized_pnl = (fill_price - cur.entry_price) * cur.qty
                cur.current_regime = regime_now
                if cur.qty <= 0.0:
                    self.positions.pop(symbol, None)

        self._update_circuit_breaker()

    def update_position_mark(self, symbol: str, current_price: float, current_regime: Optional[str] = None) -> None:
        """Update mark price and derived unrealized P&L for a tracked position."""
        pos = self.positions.get(symbol)
        if pos is None:
            return
        pos.current_price = float(current_price)
        side_mult = 1.0 if pos.side == "long" else -1.0
        pos.unrealized_pnl = (pos.current_price - pos.entry_price) * pos.qty * side_mult
        if current_regime:
            pos.current_regime = current_regime

    def build_portfolio_state(self) -> PortfolioState:
        account = self.alpaca.get_account()
        position_states = [
            PositionState(symbol=p.symbol, market_value=abs(p.current_price * p.qty), side=p.side)
            for p in self.positions.values()
        ]
        peak_equity = self._safe_float(getattr(account, "last_equity", None),
                                       self._safe_float(getattr(account, "equity", None), 0.0))
        eq = self._safe_float(getattr(account, "equity", None), 0.0)
        dd = 0.0 if peak_equity <= 0 else max((peak_equity - eq) / peak_equity, 0.0)
        return PortfolioState(
            equity=eq,
            cash=self._safe_float(getattr(account, "cash", None), 0.0),
            buying_power=self._safe_float(getattr(account, "buying_power", None), 0.0),
            positions=position_states,
            peak_equity=peak_equity,
            drawdown=dd,
            circuit_breaker_status=self.circuit_breaker.status,
        )

    def _update_circuit_breaker(self) -> None:
        try:
            state = self.build_portfolio_state()
            self.circuit_breaker.check(state, hmm_regime="unknown")
        except Exception as exc:
            logger.warning("circuit_breaker_update_failed err=%s", exc)

    def _run_stream(self) -> None:
        if self._stream is None:
            return
        try:
            self._stream.run()
        except RuntimeError:
            # RuntimeError can happen when stopping from another thread.
            pass
        except Exception as exc:
            logger.error("trade_update_stream_error err=%s", exc)

    @staticmethod
    def _safe_float(value: Any, default: float) -> float:
        try:
            if value in (None, ""):
                return float(default)
            return float(value)
        except (TypeError, ValueError):
            return float(default)
