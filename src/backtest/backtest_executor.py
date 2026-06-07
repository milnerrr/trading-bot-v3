"""Backtest executor that mirrors live signal/order flow."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Any


@dataclass
class _ActiveTrade:
    symbol: str
    side: str
    qty: int
    entry_price: float
    entry_time: datetime
    fold_id: int | None = None
    window_type: str | None = None
    params_hash: str | None = None


class BacktestExecutor:
    """Connects signal decisions, risk checks, order simulation, and logs."""

    def __init__(self, broker, order_manager, risk_manager, config) -> None:
        self.broker = broker
        self.order_manager = order_manager
        self.risk_manager = risk_manager
        self.config = config
        self._trade_log: list[dict[str, Any]] = []
        self._order_log: list[dict[str, Any]] = []
        self._pending_entries: dict[str, dict[str, Any]] = {}
        self._pending_exits: dict[str, dict[str, Any]] = {}
        self._active_trade: _ActiveTrade | None = None
        self._active_trailing_stop_order_id: str | None = None
        self._context: dict[str, Any] = {"run_id": None, "fold_id": None, "window_type": None, "params_hash": None}

    def set_context(self, *, run_id=None, fold_id=None, window_type=None, params_hash=None) -> None:
        self._context = {
            "run_id": run_id,
            "fold_id": fold_id,
            "window_type": window_type,
            "params_hash": params_hash,
        }

    def handle_signal(self, signal: str, bar, boundaries: dict, vwap: float | None, vix: float) -> None:
        _ = vwap
        if signal == "NONE":
            return
        if signal.startswith("REVERSE"):
            self.handle_exit("signal_reversal", bar)
            signal = "LONG" if signal == "REVERSE_LONG" else "SHORT"

        side = "buy" if signal == "LONG" else "sell"
        current_price = float(bar["close"])
        daily_vol = max(float(boundaries.get("avg_daily_return", 0.01) or 0.01), 0.0001)
        equity = float(self.broker.get_equity())
        qty = int(self.risk_manager.calculate_position_size(equity, current_price, daily_vol, float(vix)))
        notional = qty * current_price
        approved, reason = self.risk_manager.check_order(
            symbol=self.config["symbol"],
            qty=qty,
            side=side,
            notional_usd=notional,
            is_exit=False,
            vix_spot=float(vix),
        )
        if not approved or qty <= 0:
            self._order_log.append(
                {
                    "order_id": None,
                    "status": "rejected",
                    "reason": reason or "qty_zero",
                    "signal": signal,
                    "timestamp": bar["timestamp_et"].isoformat(),
                }
            )
            return

        order = self.order_manager.submit_market_order(self.config["symbol"], qty, side)
        self._pending_entries[order.order_id] = {
            "signal": signal,
            "bar_time": bar["timestamp_et"].to_pydatetime(),
            "qty": qty,
            "trail_percent": max(float(boundaries.get("avg_daily_return", 0.0)) * 100.0, 0.0),
        }
        self._order_log.append(
            {
                "order_id": order.order_id,
                "symbol": self.config["symbol"],
                "side": side,
                "qty": qty,
                "status": order.status,
                "signal": signal,
                "timestamp": bar["timestamp_et"].isoformat(),
            }
        )

    def handle_exit(self, exit_reason: str, bar, crossed_session_vwap: bool = False) -> None:
        position = self.broker.get_position(self.config["symbol"])
        if position is None:
            return
        if self._active_trailing_stop_order_id is not None:
            self.order_manager.cancel_order(self._active_trailing_stop_order_id)
            self._active_trailing_stop_order_id = None
        order = self.order_manager.close_position(self.config["symbol"])
        if order is None:
            return
        order.exit_reason = exit_reason
        self._pending_exits[order.order_id] = {
            "exit_reason": exit_reason,
            "crossed_session_vwap": bool(crossed_session_vwap),
        }
        self._order_log.append(
            {
                "order_id": order.order_id,
                "symbol": self.config["symbol"],
                "side": order.side,
                "qty": order.qty,
                "status": order.status,
                "signal": "EXIT",
                "exit_reason": exit_reason,
                "crossed_session_vwap": bool(crossed_session_vwap),
                "timestamp": bar["timestamp_et"].isoformat(),
            }
        )

    def process_fills(self, current_bar, next_bar) -> None:
        fills = self.order_manager.process_pending_orders(current_bar, next_bar)
        for fill in fills:
            if fill.order_id in self._pending_entries:
                entry_payload = self._pending_entries.pop(fill.order_id)
                signal = entry_payload["signal"]
                self._active_trade = _ActiveTrade(
                    symbol=fill.symbol,
                    side="LONG" if signal == "LONG" else "SHORT",
                    qty=int(fill.qty),
                    entry_price=float(fill.fill_price),
                    entry_time=fill.filled_at,
                    fold_id=self._context["fold_id"],
                    window_type=self._context["window_type"],
                    params_hash=self._context["params_hash"],
                )
                self.risk_manager.register_entry(
                    fill.symbol,
                    "long" if signal == "LONG" else "short",
                    float(fill.fill_price),
                    int(fill.qty),
                )
                trail_percent = float(entry_payload.get("trail_percent", 0.0) or 0.0)
                if trail_percent > 0:
                    stop_side = "sell" if signal == "LONG" else "buy"
                    stop_order = self.order_manager.submit_trailing_stop_order(
                        fill.symbol,
                        int(fill.qty),
                        stop_side,
                        trail_percent,
                        entry_price=float(fill.fill_price),
                        min_profit_activation_pct=self._trailing_stop_min_profit_activation_pct(),
                    )
                    stop_order.exit_reason = "trailing_stop"
                    self._active_trailing_stop_order_id = stop_order.order_id
                    self._order_log.append(
                        {
                            "order_id": stop_order.order_id,
                            "symbol": stop_order.symbol,
                            "side": stop_order.side,
                            "qty": stop_order.qty,
                            "status": stop_order.status,
                            "signal": "EXIT",
                            "exit_reason": "trailing_stop",
                            "timestamp": fill.filled_at.isoformat(),
                        }
                    )
            elif self._active_trade is not None and (
                fill.order_id in self._pending_exits or getattr(fill, "exit_reason", None) is not None
            ):
                pending_exit = self._pending_exits.pop(fill.order_id, None)
                reason = (
                    pending_exit.get("exit_reason")
                    if pending_exit is not None
                    else getattr(fill, "exit_reason", None) or "forced_exit"
                )
                crossed_session_vwap = bool(pending_exit.get("crossed_session_vwap")) if pending_exit is not None else False
                self._record_exit_fill(fill, reason, crossed_session_vwap)

            for order_entry in reversed(self._order_log):
                if order_entry.get("order_id") == fill.order_id:
                    order_entry["status"] = "filled"
                    order_entry["filled_at"] = fill.filled_at.isoformat()
                    order_entry["fill_price"] = float(fill.fill_price)
                    break

    def process_trailing_stops(self, current_bar) -> bool:
        fills = self.order_manager.process_trailing_stops(current_bar)
        triggered = False
        for fill in fills:
            if self._active_trade is None:
                continue
            reason = getattr(fill, "exit_reason", None) or "trailing_stop"
            crossed_session_vwap = reason == "vwap_take_profit"
            self._record_exit_fill(fill, reason, crossed_session_vwap)
            triggered = True

            for order_entry in reversed(self._order_log):
                if order_entry.get("order_id") == fill.order_id:
                    order_entry["status"] = "filled"
                    order_entry["filled_at"] = fill.filled_at.isoformat()
                    order_entry["fill_price"] = float(fill.fill_price)
                    break
        return triggered

    def pre_bar_risk_checks(self, bar, worst_case_price: float) -> bool:
        if self.risk_manager.current_position_entry_price is None:
            return False
        current_close = float(bar["close"])
        self.risk_manager.update_unrealized(current_close)
        hard_stopped, _ = self.risk_manager.check_hard_stop(worst_case_price, auto_close=False)
        if hard_stopped:
            self._execute_hard_stop_exit(bar)
            return True
        daily_loss_tripped, _ = self.risk_manager.check_daily_loss_intraday()
        if daily_loss_tripped:
            return True
        return False

    def force_flat(self, reason: str, bar, next_bar=None) -> None:
        _ = next_bar
        self.handle_exit(reason, bar)

    def get_trade_log(self) -> list[dict]:
        return list(self._trade_log)

    def get_order_log(self) -> list[dict]:
        return list(self._order_log)

    def _execute_hard_stop_exit(self, bar) -> None:
        if self._active_trade is None:
            return
        if self._active_trailing_stop_order_id is not None:
            self.order_manager.cancel_order(self._active_trailing_stop_order_id)
            self._active_trailing_stop_order_id = None
        risk_cfg = self.config.get("risk_manager", {})
        hard_stop_pct = float(risk_cfg.get("hard_stop_pct", 0.0) or 0.0)
        if hard_stop_pct <= 0:
            return
        entry_price = float(self._active_trade.entry_price)
        is_long = self._active_trade.side == "LONG"
        trigger = entry_price * (1.0 - (hard_stop_pct / 100.0)) if is_long else entry_price * (1.0 + (hard_stop_pct / 100.0))
        bar_open = float(bar["open"])
        if is_long and bar_open <= trigger:
            trigger_base = min(bar_open, trigger)
        elif (not is_long) and bar_open >= trigger:
            trigger_base = max(bar_open, trigger)
        else:
            trigger_base = trigger
        slippage_bps = float(self.order_manager.execution_cfg.get("slippage_bps_per_side", 0.0))
        if is_long:
            fill_price = trigger_base * (1.0 - (slippage_bps / 10_000.0))
            side = "sell"
        else:
            fill_price = trigger_base * (1.0 + (slippage_bps / 10_000.0))
            side = "buy"
        fill = self.order_manager.submit_forced_exit(
            symbol=self._active_trade.symbol,
            qty=self._active_trade.qty,
            side=side,
            fill_price=fill_price,
            filled_at=bar["timestamp_et"].to_pydatetime(),
            exit_reason="hard_stop",
        )
        self._order_log.append(
            {
                "order_id": fill.order_id,
                "symbol": fill.symbol,
                "side": fill.side,
                "qty": fill.qty,
                "status": "filled",
                "signal": "EXIT",
                "exit_reason": "hard_stop",
                "timestamp": bar["timestamp_et"].isoformat(),
                "filled_at": fill.filled_at.isoformat(),
                "fill_price": float(fill.fill_price),
            }
        )
        self._record_exit_fill(fill, "hard_stop")

    def _record_exit_fill(self, fill, reason: str, crossed_session_vwap: bool = False) -> None:
        if self._active_trade is None:
            return
        side_mult = 1.0 if self._active_trade.side == "LONG" else -1.0
        pnl = (float(fill.fill_price) - self._active_trade.entry_price) * self._active_trade.qty * side_mult
        hold_minutes = (fill.filled_at - self._active_trade.entry_time).total_seconds() / 60.0
        self.risk_manager.update_pnl(pnl)
        self.risk_manager.clear_entry(fill.symbol)
        self._active_trailing_stop_order_id = None
        self._trade_log.append(
            {
                "run_id": self._context["run_id"],
                "fold_id": self._active_trade.fold_id,
                "window_type": self._active_trade.window_type,
                "symbol": fill.symbol,
                "side": self._active_trade.side,
                "entry_time": self._active_trade.entry_time.isoformat(),
                "exit_time": fill.filled_at.isoformat(),
                "entry_price": self._active_trade.entry_price,
                "exit_price": float(fill.fill_price),
                "qty": self._active_trade.qty,
                "notional": self._active_trade.qty * self._active_trade.entry_price,
                "pnl_usd": pnl,
                "pnl_pct": ((float(fill.fill_price) / self._active_trade.entry_price) - 1.0) * 100.0 * side_mult,
                "exit_reason": reason,
                "crossed_session_vwap": bool(crossed_session_vwap),
                "holding_minutes": hold_minutes,
                "params_hash": self._active_trade.params_hash,
            }
        )
        self._active_trade = None

    def _trailing_stop_min_profit_activation_pct(self) -> float:
        trailing_cfg = self.config.get("trailing_stop", {})
        return max(float(trailing_cfg.get("min_profit_activation_pct", 0.3) or 0.3), 0.0)
