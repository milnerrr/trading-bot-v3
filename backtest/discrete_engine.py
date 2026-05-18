"""Discrete per-strategy trade simulation (no look-ahead)."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

import pandas as pd

from core.intraday_strategies.context import CooldownState, OpenPositionState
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

    def __init__(
        self,
        *,
        initial_capital: float = 100_000.0,
        commission_pct: float = 0.0025,
        slippage_pct: float = 0.0005,
        fill_delay_bars: int = 1,
        cooldown_bars_after_stop: int = 12,
        symbol: str = "BTC/USD",
    ) -> None:
        self.symbol = str(symbol)
        self.initial_capital = float(initial_capital)
        self.commission_pct = float(commission_pct)
        self.slippage_pct = float(slippage_pct)
        self.fill_delay_bars = max(0, int(fill_delay_bars))
        self.cooldown_bars_after_stop = int(cooldown_bars_after_stop)
        self.cash = self.initial_capital
        self.positions: Dict[str, DiscretePosition] = {}
        self.pending_entry: Optional[Dict[str, Any]] = None
        self.cooldowns: Dict[str, CooldownState] = {}
        self.trades: List[DiscreteTrade] = []
        self.rejected_signals: List[Dict[str, Any]] = []
        self.equity_rows: List[Dict[str, Any]] = []

    def _key(self, strategy_id: str, symbol: str) -> str:
        return f"{strategy_id}:{symbol}"

    def in_cooldown(self, strategy_id: str, symbol: str) -> bool:
        cd = self.cooldowns.get(self._key(strategy_id, symbol))
        return cd is not None and cd.bars_remaining > 0

    def apply_signal(self, signal: Signal, *, bar_index: int, bar_time: Any) -> None:
        """Queue entry for fill after ``fill_delay_bars`` (signal uses prior bar close)."""
        if signal is None:
            return
        sid = str((signal.metadata or {}).get("intraday_strategy_id", signal.strategy_name))
        sym = str(signal.symbol)
        if self.in_cooldown(sid, sym):
            self.rejected_signals.append({"reason": "cooldown", "bar_index": bar_index, "signal": sid})
            return
        if self._key(sid, sym) in self.positions:
            self.rejected_signals.append({"reason": "already_open", "bar_index": bar_index, "signal": sid})
            return
        if self.pending_entry is not None:
            self.rejected_signals.append({"reason": "pending_entry", "bar_index": bar_index, "signal": sid})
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
            metadata=dict(sig.metadata or {}),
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
        strategy_exit: Optional[Dict[str, bool]] = None,
    ) -> None:
        """Intra-bar: stop before TP on ambiguous bars (conservative)."""
        self._fill_pending(bar_index, open_px, bar_time)
        strategy_exit = strategy_exit or {}
        to_close: List[str] = []
        for key, pos in list(self.positions.items()):
            exit_px: Optional[float] = None
            reason = ""
            if low_px <= pos.stop_loss:
                exit_px = float(pos.stop_loss) * (1.0 - self.slippage_pct)
                reason = "stop"
            elif pos.take_profit is not None and high_px >= float(pos.take_profit):
                exit_px = float(pos.take_profit) * (1.0 - self.slippage_pct)
                reason = "take_profit"
            elif strategy_exit.get(key):
                exit_px = float(close_px) * (1.0 - self.slippage_pct)
                reason = "strategy_exit"
            if exit_px is not None:
                self._close_position(key, pos, exit_px, bar_time, reason)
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
        if reason == "stop":
            sid, sym = pos.strategy_id, str(pos.signal.symbol)
            self.cooldowns[self._key(sid, sym)] = CooldownState(
                strategy_id=sid,
                symbol=sym,
                bars_remaining=self.cooldown_bars_after_stop,
                last_stop_bar_index=0,
            )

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
