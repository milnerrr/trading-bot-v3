"""Discrete per-strategy trade simulation (no look-ahead)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import pandas as pd

from core.intraday_strategies.context import CooldownState
from core.intraday_strategies.metadata import has_minimum_reward_after_fees
from core.regime_strategies import Direction, Signal


@dataclass
class DiscreteTrade:
    symbol: str
    strategy_id: str
    entry_time: Any
    exit_time: Any
    entry_price: float
    exit_price: float
    qty: float
    gross_pnl: float
    fees: float
    net_pnl: float
    exit_reason: str
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class DiscretePosition:
    signal: Signal
    strategy_id: str
    entry_price: float
    qty: float
    stop_loss: float
    take_profit: Optional[float]
    entry_bar_index: int
    entry_time: Any
    metadata: Dict[str, Any] = field(default_factory=dict)


class DiscreteBacktestEngine:
    """One open position per (strategy_id, symbol); causal bar updates."""

    _REQUIRED_REJECTION_REASONS = (
        "fee_edge",
        "existing_position",
        "cooldown",
        "regime_filter",
        "risk_manager",
        "invalid_signal",
    )

    def __init__(
        self,
        *,
        initial_capital: float = 100_000.0,
        commission_pct: float = 0.0025,
        slippage_pct: float = 0.0005,
        fill_delay_bars: int = 1,
        cooldown_bars_after_stop: int = 12,
        strategy_cooldown_bars: Optional[Dict[str, int]] = None,
        min_expected_edge_vs_fees: float = 1.5,
        same_bar_exit_policy: str = "conservative",
        symbol: str = "BTC/USD",
    ) -> None:
        self.symbol = str(symbol)
        self.initial_capital = float(initial_capital)
        self.commission_pct = float(commission_pct)
        self.slippage_pct = float(slippage_pct)
        self.fill_delay_bars = max(0, int(fill_delay_bars))
        self.cooldown_bars_after_stop = int(cooldown_bars_after_stop)
        self.strategy_cooldown_bars = {
            str(k): int(v) for k, v in (strategy_cooldown_bars or {}).items()
        }
        self.min_expected_edge_vs_fees = float(min_expected_edge_vs_fees)
        self.same_bar_exit_policy = str(same_bar_exit_policy or "conservative").strip().lower()
        self.cash = self.initial_capital
        self.positions: Dict[str, DiscretePosition] = {}
        self.pending_entry: Optional[Dict[str, Any]] = None
        self.cooldowns: Dict[str, CooldownState] = {}
        self.trades: List[DiscreteTrade] = []
        self.rejected_signals: List[Dict[str, Any]] = []
        self.equity_rows: List[Dict[str, Any]] = []
        self.same_bar_exit_count: int = 0
        self.ambiguous_same_bar_exit_count: int = 0
        self.filled_entries: List[Dict[str, Any]] = []

    def _key(self, strategy_id: str, symbol: str) -> str:
        return f"{strategy_id}:{symbol}"

    def in_cooldown(self, strategy_id: str, symbol: str) -> bool:
        cd = self.cooldowns.get(self._key(strategy_id, symbol))
        return cd is not None and cd.bars_remaining > 0

    def apply_signal(self, signal: Signal, *, bar_index: int, bar_time: Any) -> None:
        """Queue entry for fill after ``fill_delay_bars`` (signal uses prior bar close)."""
        if signal is None:
            self.reject_signal(reason="invalid_signal", bar_index=bar_index, signal=None, bar_time=bar_time)
            return
        sid = str((signal.metadata or {}).get("intraday_strategy_id", getattr(signal, "strategy_name", "unknown")))
        sym = str(getattr(signal, "symbol", self.symbol))
        if not self._valid_long_signal(signal):
            self.reject_signal(reason="invalid_signal", bar_index=bar_index, signal=signal, bar_time=bar_time)
            return
        fee_reason, fee_threshold = self._fee_edge_reject_reason(signal)
        if fee_reason is not None:
            self.reject_signal(
                reason="fee_edge",
                bar_index=bar_index,
                signal=signal,
                bar_time=bar_time,
                details={"detail": fee_reason, "fee_edge_threshold_pct": fee_threshold},
            )
            return
        if self.in_cooldown(sid, sym):
            self.reject_signal(reason="cooldown", bar_index=bar_index, signal=signal, bar_time=bar_time)
            return
        if self._key(sid, sym) in self.positions:
            self.reject_signal(
                reason="existing_position",
                bar_index=bar_index,
                signal=signal,
                bar_time=bar_time,
            )
            return
        if self.pending_entry is not None:
            self.reject_signal(
                reason="existing_position",
                bar_index=bar_index,
                signal=signal,
                bar_time=bar_time,
                details={"detail": "pending_entry"},
            )
            return
        self.pending_entry = {
            "signal": signal,
            "strategy_id": sid,
            "execute_at_bar": bar_index + self.fill_delay_bars,
            "queued_at": bar_time,
        }

    def _fill_pending(self, bar_index: int, open_px: float, bar_time: Any) -> None:
        if self.pending_entry is None:
            return
        if bar_index < int(self.pending_entry["execute_at_bar"]):
            return
        sig: Signal = self.pending_entry["signal"]
        sid = self.pending_entry["strategy_id"]
        sym = str(sig.symbol)
        slip = 1.0 + self.slippage_pct
        entry_px = float(open_px) * slip
        equity = self._equity(open_px)
        pct = float(sig.position_size_pct) * float(sig.leverage)
        notional = equity * pct
        if entry_px <= 0 or notional <= 0:
            self.pending_entry = None
            return
        qty = notional / entry_px
        fee = notional * self.commission_pct
        self.cash -= notional + fee
        self.positions[self._key(sid, sym)] = DiscretePosition(
            signal=sig,
            strategy_id=sid,
            entry_price=entry_px,
            qty=qty,
            stop_loss=float(sig.stop_loss),
            take_profit=float(sig.take_profit) if sig.take_profit else None,
            entry_bar_index=bar_index,
            entry_time=bar_time,
            metadata={
                **dict(sig.metadata or {}),
                "original_stop_loss": float(sig.stop_loss),
                "high_water_price": entry_px,
            },
        )
        self.filled_entries.append(
            {
                "timestamp": bar_time,
                "strategy_id": sid,
                "symbol": sym,
            }
        )
        self.pending_entry = None

    def update_open_positions(
        self,
        *,
        bar_index: int,
        bar_time: Any,
        open_px: float,
        high_px: float,
        low_px: float,
        close_px: float,
        strategy_exit: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Intra-bar: stop before TP on ambiguous bars (conservative)."""
        self._fill_pending(bar_index, open_px, bar_time)
        strategy_exit = strategy_exit or {}
        to_close: List[str] = []
        for key, pos in list(self.positions.items()):
            meta = pos.metadata
            original_stop = float(meta.get("original_stop_loss", pos.stop_loss))
            if bool(meta.get("enable_trailing_atr", False)):
                atr_value = float(meta.get("atr", 0.0) or 0.0)
                high_water = max(float(meta.get("high_water_price", pos.entry_price)), float(high_px))
                meta["high_water_price"] = high_water
                trail_after = float(meta.get("trail_after_atr_multiple", 1.0) or 1.0)
                trailing_mult = float(meta.get("trailing_atr_multiple", 1.5) or 1.5)
                if atr_value > 0.0 and high_water - float(pos.entry_price) >= trail_after * atr_value:
                    trailed_stop = high_water - trailing_mult * atr_value
                    if trailed_stop > float(pos.stop_loss):
                        pos.stop_loss = float(trailed_stop)
                        meta["trailing_stop_loss"] = float(trailed_stop)
                    if float(pos.stop_loss) > original_stop:
                        meta["trailing_active"] = True
            exit_px: Optional[float] = None
            reason = ""
            stop_hit = low_px <= pos.stop_loss
            tp_hit = pos.take_profit is not None and high_px >= float(pos.take_profit)
            same_bar = int(bar_index) == int(pos.entry_bar_index)
            stop_reason = (
                "trailing_stop"
                if bool(meta.get("trailing_active", False)) and float(pos.stop_loss) > original_stop
                else "stop"
            )
            if same_bar and self.same_bar_exit_policy == "conservative":
                tp_hit = False
            if stop_hit and tp_hit:
                self.ambiguous_same_bar_exit_count += 1
                exit_px = float(pos.stop_loss) * (1.0 - self.slippage_pct)
                reason = "ambiguous_stop_first"
            elif stop_hit:
                exit_px = float(pos.stop_loss) * (1.0 - self.slippage_pct)
                reason = stop_reason
            elif tp_hit:
                exit_px = float(pos.take_profit) * (1.0 - self.slippage_pct)
                reason = "take_profit"
            elif strategy_exit.get(key):
                exit_px = float(close_px) * (1.0 - self.slippage_pct)
                exit_spec = strategy_exit.get(key)
                reason = str(exit_spec) if not isinstance(exit_spec, bool) else "strategy_exit"
            elif int(meta.get("max_hold_bars", 0) or 0) > 0 and (
                int(bar_index) - int(pos.entry_bar_index)
            ) >= int(meta.get("max_hold_bars", 0) or 0):
                exit_px = float(close_px) * (1.0 - self.slippage_pct)
                reason = "time_stop"
            if exit_px is not None:
                if same_bar:
                    self.same_bar_exit_count += 1
                self._close_position(key, pos, exit_px, bar_index, bar_time, reason)
                to_close.append(key)
        for key in to_close:
            self.positions.pop(key, None)

        for cd in self.cooldowns.values():
            if cd.bars_remaining > 0:
                cd.bars_remaining -= 1

        eq = self._equity(close_px)
        self.equity_rows.append(
            {
                "timestamp": bar_time,
                "symbol": self.symbol,
                "equity": eq,
                "cash": self.cash,
                "close": float(close_px),
                "shares": sum(p.qty for p in self.positions.values()),
                "open_positions": len(self.positions),
                "bar_index": bar_index,
            }
        )

    def _equity(self, mark_px: float) -> float:
        eq = self.cash
        for pos in self.positions.values():
            eq += pos.qty * mark_px
        return eq

    def _close_position(
        self,
        key: str,
        pos: DiscretePosition,
        exit_px: float,
        bar_index: int,
        bar_time: Any,
        reason: str,
    ) -> None:
        proceeds = pos.qty * exit_px
        fee = proceeds * self.commission_pct
        self.cash += proceeds - fee
        gross = (exit_px - pos.entry_price) * pos.qty
        fees = (
            pos.qty * pos.entry_price * self.commission_pct
            + fee
        )
        net = gross - fees
        meta = dict(pos.metadata)
        meta["exit_reason"] = reason
        self.trades.append(
            DiscreteTrade(
                symbol=pos.signal.symbol,
                strategy_id=pos.strategy_id,
                entry_time=pos.entry_time,
                exit_time=bar_time,
                entry_price=pos.entry_price,
                exit_price=exit_px,
                qty=pos.qty,
                gross_pnl=gross,
                fees=fees,
                net_pnl=net,
                exit_reason=reason,
                metadata=meta,
            )
        )
        if reason in {"stop", "ambiguous_stop_first", "trailing_stop"}:
            sid, sym = pos.strategy_id, str(pos.signal.symbol)
            cooldown_bars = int(self.strategy_cooldown_bars.get(sid, self.cooldown_bars_after_stop))
            self.cooldowns[self._key(sid, sym)] = CooldownState(
                strategy_id=sid,
                symbol=sym,
                bars_remaining=cooldown_bars,
                last_stop_bar_index=int(bar_index),
            )

    def reject_signal(
        self,
        *,
        reason: str,
        bar_index: int,
        signal: Optional[Signal],
        bar_time: Any,
        details: Optional[Dict[str, Any]] = None,
    ) -> None:
        meta = dict(getattr(signal, "metadata", {}) or {}) if signal is not None else {}
        expected_edge = meta.get("expected_edge_pct")
        fee_rt = meta.get("estimated_round_trip_fee_pct")
        entry = getattr(signal, "entry_price", None) if signal is not None else None
        tp = getattr(signal, "take_profit", None) if signal is not None else None
        sid = str(meta.get("intraday_strategy_id", getattr(signal, "strategy_name", "unknown")))
        sym = str(getattr(signal, "symbol", self.symbol)) if signal is not None else self.symbol
        row: Dict[str, Any] = {
            "timestamp": bar_time,
            "bar_index": int(bar_index),
            "reason": str(reason),
            "strategy_id": sid,
            "symbol": sym,
            "expected_edge_pct": expected_edge,
            "estimated_round_trip_fee_pct": fee_rt,
            "fee_edge_threshold_pct": (
                float(fee_rt) * self.min_expected_edge_vs_fees if fee_rt is not None else None
            ),
            "entry_price": entry,
            "take_profit": tp,
        }
        if details:
            row.update(details)
        self.rejected_signals.append(row)

    def rejected_by_reason(self) -> Dict[str, int]:
        counts: Dict[str, int] = {k: 0 for k in self._REQUIRED_REJECTION_REASONS}
        for row in self.rejected_signals:
            k = str(row.get("reason", "invalid_signal"))
            counts[k] = int(counts.get(k, 0)) + 1
        return counts

    def rejected_signals_dataframe(self) -> pd.DataFrame:
        return pd.DataFrame(self.rejected_signals)

    def filled_entries_by_strategy(self) -> Dict[str, int]:
        counts: Dict[str, int] = {}
        for row in self.filled_entries:
            sid = str(row.get("strategy_id", "unknown"))
            counts[sid] = int(counts.get(sid, 0)) + 1
        return counts

    def rejected_counts_by_strategy_reason(self) -> Dict[str, Dict[str, int]]:
        out: Dict[str, Dict[str, int]] = {}
        for row in self.rejected_signals:
            sid = str(row.get("strategy_id", "unknown"))
            reason = str(row.get("reason", "invalid_signal"))
            if sid not in out:
                out[sid] = {}
            out[sid][reason] = int(out[sid].get(reason, 0)) + 1
        return out

    def trade_exit_counts_by_strategy(self) -> Dict[str, Dict[str, int]]:
        out: Dict[str, Dict[str, int]] = {}
        for trade in self.trades:
            sid = str(trade.strategy_id)
            if sid not in out:
                out[sid] = {}
            reason = str(trade.exit_reason)
            out[sid][reason] = int(out[sid].get(reason, 0)) + 1
        return out

    def _valid_long_signal(self, signal: Signal) -> bool:
        if getattr(signal, "direction", None) != Direction.LONG:
            return False
        try:
            entry = float(getattr(signal, "entry_price", 0.0))
            stop = float(getattr(signal, "stop_loss", 0.0))
        except (TypeError, ValueError):
            return False
        return entry > 0.0 and stop > 0.0

    def _fee_edge_reject_reason(self, signal: Signal) -> tuple[Optional[str], Optional[float]]:
        meta = dict(getattr(signal, "metadata", {}) or {})
        edge = meta.get("expected_edge_pct")
        fee_rt = meta.get("estimated_round_trip_fee_pct")
        if edge is None or fee_rt is None:
            return None, None
        try:
            edge_f = float(edge)
            fee_f = float(fee_rt)
        except (TypeError, ValueError):
            return "invalid_fee_metadata", None
        threshold = fee_f * self.min_expected_edge_vs_fees
        if edge_f < threshold:
            return f"expected_edge_below_threshold({edge_f:.6f}<{threshold:.6f})", threshold
        if not has_minimum_reward_after_fees(
            getattr(signal, "entry_price", None),
            getattr(signal, "take_profit", None),
            fee_f,
            self.min_expected_edge_vs_fees,
        ):
            return "take_profit_edge_below_threshold", threshold
        return None, threshold

    def trades_dataframe(self) -> pd.DataFrame:
        if not self.trades:
            return pd.DataFrame()
        rows = []
        for t in self.trades:
            rows.append(
                {
                    "symbol": t.symbol,
                    "strategy_id": t.strategy_id,
                    "entry_time": t.entry_time,
                    "exit_time": t.exit_time,
                    "entry_price": t.entry_price,
                    "exit_price": t.exit_price,
                    "qty": t.qty,
                    "gross_pnl": t.gross_pnl,
                    "fees": t.fees,
                    "net_pnl": t.net_pnl,
                    "exit_reason": t.exit_reason,
                    **{f"meta_{k}": v for k, v in t.metadata.items()},
                }
            )
        return pd.DataFrame(rows)

    def equity_dataframe(self) -> pd.DataFrame:
        return pd.DataFrame(self.equity_rows)
