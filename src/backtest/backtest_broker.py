"""Broker/account simulator for deterministic backtest execution."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Any


@dataclass
class BacktestPosition:
    symbol: str
    qty: int
    avg_entry_price: float
    last_price: float
    entry_time: datetime | None = None
    consecutive_boundary_breach_bars: int = 0

    @property
    def side(self) -> str:
        return "long" if self.qty > 0 else "short"


@dataclass
class FillEvent:
    order_id: str
    symbol: str
    qty: int
    side: str
    fill_price: float
    filled_at: datetime
    exit_reason: str | None = None


class BacktestBroker:
    """Tracks account equity, buying power, positions, and trade PnL."""

    def __init__(self, initial_equity: float, config: dict) -> None:
        if initial_equity <= 0:
            raise ValueError("initial_equity must be positive")
        self.config = config
        self.initial_equity = float(initial_equity)
        self.intraday_margin_multiplier = float(
            config.get("risk_simulation", {}).get("intraday_margin_multiplier", 4.0)
        )

        self.cash = float(initial_equity)
        self.realised_pnl = 0.0
        self.unrealised_pnl = 0.0
        self.equity = float(initial_equity)
        self.buying_power = float(initial_equity) * self.intraday_margin_multiplier
        self.positions: dict[str, BacktestPosition] = {}
        self.open_orders: list[Any] = []
        self.closed_trades: list[dict[str, Any]] = []
        self.last_prices: dict[str, float] = {}

        self.session_start_equity = float(initial_equity)
        self.session_realised_pnl = 0.0
        self.session_unrealised_pnl = 0.0

    def get_account(self) -> dict[str, float]:
        self._refresh_account_state()
        return {
            "cash": self.cash,
            "realised_pnl": self.realised_pnl,
            "unrealised_pnl": self.unrealised_pnl,
            "equity": self.equity,
            "buying_power": self.buying_power,
            "session_start_equity": self.session_start_equity,
            "session_realised_pnl": self.session_realised_pnl,
            "session_unrealised_pnl": self.session_unrealised_pnl,
        }

    def get_equity(self) -> float:
        self._refresh_account_state()
        return self.equity

    def get_buying_power(self) -> float:
        self._refresh_account_state()
        return self.buying_power

    def get_positions(self) -> list[BacktestPosition]:
        return list(self.positions.values())

    def get_position(self, symbol: str):
        return self.positions.get(symbol)

    def mark_to_market(self, symbol: str, price: float, timestamp) -> None:
        if price <= 0:
            raise ValueError("mark_to_market price must be positive")
        if symbol in self.positions:
            self.positions[symbol].last_price = float(price)
        self.last_prices[symbol] = float(price)
        _ = timestamp
        self._refresh_account_state()

    def apply_fill(self, fill_event: FillEvent) -> None:
        symbol = fill_event.symbol
        qty = int(fill_event.qty)
        price = float(fill_event.fill_price)
        side = fill_event.side.lower()
        if qty <= 0:
            raise ValueError("fill quantity must be positive")
        if price <= 0:
            raise ValueError("fill price must be positive")
        if side not in {"buy", "sell"}:
            raise ValueError("fill side must be buy or sell")

        signed_qty = qty if side == "buy" else -qty
        self.cash -= signed_qty * price
        self.last_prices[symbol] = price

        existing = self.positions.get(symbol)
        if existing is None:
            self.positions[symbol] = BacktestPosition(
                symbol=symbol,
                qty=signed_qty,
                avg_entry_price=price,
                last_price=price,
                entry_time=fill_event.filled_at,
            )
            self._refresh_account_state()
            return

        self._apply_to_existing_position(existing, signed_qty, price, fill_event)
        if existing.qty == 0:
            del self.positions[symbol]
        self._refresh_account_state()

    def reset_session(self) -> None:
        self._refresh_account_state()
        self.session_start_equity = self.equity
        self.session_realised_pnl = 0.0
        self.session_unrealised_pnl = 0.0

    def _apply_to_existing_position(
        self,
        position: BacktestPosition,
        signed_qty: int,
        fill_price: float,
        fill_event: FillEvent,
    ) -> None:
        old_qty = position.qty
        new_qty = old_qty + signed_qty
        if old_qty > 0 and signed_qty < 0:
            closing_qty = min(old_qty, abs(signed_qty))
            pnl = (fill_price - position.avg_entry_price) * closing_qty
            self._book_realised_pnl(position.symbol, pnl, closing_qty, fill_price, fill_event)
        elif old_qty < 0 and signed_qty > 0:
            closing_qty = min(abs(old_qty), signed_qty)
            pnl = (position.avg_entry_price - fill_price) * closing_qty
            self._book_realised_pnl(position.symbol, pnl, closing_qty, fill_price, fill_event)

        if old_qty == 0 or old_qty * signed_qty > 0:
            total_abs = abs(old_qty) + abs(signed_qty)
            weighted_cost = (position.avg_entry_price * abs(old_qty)) + (fill_price * abs(signed_qty))
            position.avg_entry_price = weighted_cost / total_abs
        elif new_qty == 0:
            position.avg_entry_price = fill_price
        elif old_qty * new_qty < 0:
            position.avg_entry_price = fill_price
            position.entry_time = fill_event.filled_at
            position.consecutive_boundary_breach_bars = 0

        position.qty = new_qty
        position.last_price = fill_price

    def _book_realised_pnl(
        self,
        symbol: str,
        pnl: float,
        qty: int,
        fill_price: float,
        fill_event: FillEvent,
    ) -> None:
        self.realised_pnl += float(pnl)
        self.session_realised_pnl += float(pnl)
        self.closed_trades.append(
            {
                "symbol": symbol,
                "qty": qty,
                "fill_price": fill_price,
                "pnl_usd": float(pnl),
                "filled_at": fill_event.filled_at.isoformat(),
                "exit_reason": fill_event.exit_reason,
                "order_id": fill_event.order_id,
            }
        )

    def _refresh_account_state(self) -> None:
        unrealised = 0.0
        gross_open_exposure = 0.0
        net_position_value = 0.0
        for symbol, pos in self.positions.items():
            mark = self.last_prices.get(symbol, pos.last_price if pos.last_price > 0 else pos.avg_entry_price)
            gross_open_exposure += abs(pos.qty) * mark
            net_position_value += pos.qty * mark
            direction = 1.0 if pos.qty > 0 else -1.0
            unrealised += (mark - pos.avg_entry_price) * abs(pos.qty) * direction
            pos.last_price = mark

        self.unrealised_pnl = unrealised
        self.session_unrealised_pnl = unrealised
        self.equity = self.cash + net_position_value
        self.buying_power = max((self.equity * self.intraday_margin_multiplier) - gross_open_exposure, 0.0)
