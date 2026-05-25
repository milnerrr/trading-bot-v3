"""Discord webhook notifier for SPY bot events."""

from __future__ import annotations

import asyncio
import inspect
import logging
from datetime import datetime
from typing import Any

import aiohttp
import pytz


LOGGER = logging.getLogger(__name__)
NY_TZ = pytz.timezone("America/New_York")


class NotifyEvent:
    SESSION_START = "session_start"
    SESSION_END = "session_end"
    SIGNAL_FIRED = "signal_fired"
    ORDER_SUBMITTED = "order_submitted"
    ORDER_FILLED = "order_filled"
    POSITION_CLOSED = "position_closed"
    STOP_TRIGGERED = "stop_triggered"
    RISK_REJECTED = "risk_rejected"
    DAILY_LOSS_HALT = "daily_loss_halt"
    VIX_EMERGENCY = "vix_emergency"
    BOT_ERROR = "bot_error"
    REGIME_CHANGE = "regime_change"


COLOURS = {
    NotifyEvent.SESSION_START: 0x3498DB,
    NotifyEvent.SESSION_END: 0x95A5A6,
    NotifyEvent.SIGNAL_FIRED: 0xF39C12,
    NotifyEvent.ORDER_SUBMITTED: 0xF1C40F,
    NotifyEvent.ORDER_FILLED: 0x2ECC71,
    NotifyEvent.POSITION_CLOSED: 0x2ECC71,
    NotifyEvent.STOP_TRIGGERED: 0xE67E22,
    NotifyEvent.RISK_REJECTED: 0x9B59B6,
    NotifyEvent.DAILY_LOSS_HALT: 0xE74C3C,
    NotifyEvent.VIX_EMERGENCY: 0xC0392B,
    NotifyEvent.BOT_ERROR: 0xC0392B,
    NotifyEvent.REGIME_CHANGE: 0xF39C12,
}


def regime_label(vix: float | None) -> str:
    if vix is None:
        return "UNKNOWN"
    if vix < 20:
        return "NORMAL"
    if vix < 40:
        return "ELEVATED"
    if vix < 60:
        return "EXTREME"
    return "EMERGENCY"


class DiscordNotifier:
    """Async Discord notifier that never raises into trading logic."""

    def __init__(self, webhook_url: str, enabled: bool = True) -> None:
        self.webhook_url = webhook_url
        self.enabled = enabled and bool(webhook_url)

    async def notify(
        self,
        event: str,
        title: str,
        fields: dict[str, Any],
        colour: int | None = None,
    ) -> None:
        if not self.enabled:
            return
        payload = {
            "username": "SPY-Bot",
            "embeds": [
                {
                    "title": title,
                    "color": colour if colour is not None else COLOURS.get(event, 0x95A5A6),
                    "fields": [
                        {"name": str(key), "value": str(value), "inline": False}
                        for key, value in fields.items()
                    ],
                    "timestamp": datetime.now(tz=NY_TZ).isoformat(),
                }
            ],
        }
        try:
            await self._post_with_retries(payload)
        except Exception as exc:  # pragma: no cover - notifier must isolate all failures
            LOGGER.warning("Discord notification failed for %s: %s", event, exc)

    async def session_start(
        self,
        equity: float,
        buying_power: float,
        upper_boundary: float,
        lower_boundary: float,
        vix: float,
        regime: str,
    ) -> None:
        await self.notify(
            NotifyEvent.SESSION_START,
            "Session Start",
            {
                "Equity": self._money(equity),
                "Buying Power": self._money(buying_power),
                "Upper Boundary": self._money(upper_boundary),
                "Lower Boundary": self._money(lower_boundary),
                "VIX": f"{vix:.1f}",
                "Regime": regime,
            },
        )

    async def session_end(
        self,
        session_pnl: float,
        trade_count: int,
        win_count: int,
        loss_count: int,
        equity: float,
    ) -> None:
        await self.notify(
            NotifyEvent.SESSION_END,
            "Session End",
            {
                "Session P&L": self._money(session_pnl),
                "Trades": trade_count,
                "Wins": win_count,
                "Losses": loss_count,
                "Equity": self._money(equity),
            },
        )

    async def signal_fired(
        self,
        direction: str,
        price: float,
        upper_boundary: float,
        lower_boundary: float,
        vix: float | None,
    ) -> None:
        await self.notify(
            NotifyEvent.SIGNAL_FIRED,
            f"Signal Fired - {direction}",
            {
                "Direction": direction,
                "Current Price": self._money(price),
                "Upper Boundary": self._money(upper_boundary),
                "Lower Boundary": self._money(lower_boundary),
                "VIX": "UNKNOWN" if vix is None else f"{vix:.1f}",
                "Regime": regime_label(vix),
            },
        )

    async def order_submitted(self, symbol: str, side: str, qty: int, order_type: str, order_id: str) -> None:
        await self.notify(
            NotifyEvent.ORDER_SUBMITTED,
            "Order Submitted",
            {"Symbol": symbol, "Side": side, "Qty": qty, "Order Type": order_type, "Order ID": order_id},
        )

    async def order_filled(self, symbol: str, side: str, qty: int, fill_price: float, order_id: str) -> None:
        await self.notify(
            NotifyEvent.ORDER_FILLED,
            "Order Filled",
            {"Symbol": symbol, "Side": side, "Qty": qty, "Fill Price": self._money(fill_price), "Order ID": order_id},
        )

    async def position_closed(
        self,
        symbol: str,
        side: str,
        entry_price: float,
        exit_price: float,
        qty: int,
        pnl_usd: float,
        pnl_pct: float,
        exit_reason: str,
    ) -> None:
        colour = 0x2ECC71 if pnl_usd >= 0 else 0xE74C3C
        result = "PROFIT" if pnl_usd >= 0 else "LOSS"
        await self.notify(
            NotifyEvent.POSITION_CLOSED,
            f"Position Closed - {result}",
            {
                "Symbol": symbol,
                "Side": side,
                "Entry": self._money(entry_price),
                "Exit": self._money(exit_price),
                "Qty": qty,
                "P&L": f"{self._money(pnl_usd)} ({pnl_pct:+.2f}%)",
                "Exit Reason": exit_reason,
            },
            colour=colour,
        )

    async def stop_triggered(self, symbol: str, side: str, stop_price: float, fill_price: float) -> None:
        await self.notify(
            NotifyEvent.STOP_TRIGGERED,
            "Stop Triggered",
            {
                "Symbol": symbol,
                "Side": side,
                "Stop Price": self._money(stop_price),
                "Fill Price": self._money(fill_price),
            },
        )

    async def risk_rejected(self, reason: str, symbol: str, side: str, proposed_notional: float) -> None:
        await self.notify(
            NotifyEvent.RISK_REJECTED,
            "Risk Rejected",
            {"Reason": reason, "Symbol": symbol, "Side": side, "Proposed Notional": self._money(proposed_notional)},
        )

    async def daily_loss_halt(self, session_pnl: float, limit_usd: float, equity: float) -> None:
        await self.notify(
            NotifyEvent.DAILY_LOSS_HALT,
            "HALTED - Daily Loss Limit",
            {
                "Session P&L": self._money(session_pnl),
                "Limit": self._money(limit_usd),
                "Equity": self._money(equity),
            },
        )

    async def vix_emergency(self, vix_spot: float, threshold: float) -> None:
        await self.notify(
            NotifyEvent.VIX_EMERGENCY,
            "HALTED - VIX Emergency",
            {"VIX": f"{vix_spot:.1f}", "Threshold": f"{threshold:.1f}"},
        )

    async def bot_error(self, error_type: str, message: str, module: str) -> None:
        await self.notify(
            NotifyEvent.BOT_ERROR,
            "Bot Error",
            {"Type": error_type, "Message": message, "Module": module},
        )

    async def regime_change(self, vix_spot: float, previous_regime: str, new_regime: str) -> None:
        await self.notify(
            NotifyEvent.REGIME_CHANGE,
            "Regime Change",
            {"VIX": f"{vix_spot:.1f}", "Previous": previous_regime, "New": new_regime},
        )

    async def _post_with_retries(self, payload: dict[str, Any]) -> None:
        for attempt in range(3):
            async with aiohttp.ClientSession() as session:
                post_result = session.post(self.webhook_url, json=payload, timeout=10)
                if inspect.isawaitable(post_result):
                    post_result = await post_result
                async with post_result as response:
                    if response.status < 500 and response.status != 429:
                        return
            if attempt < 2:
                await asyncio.sleep(2)

    @staticmethod
    def _money(value: float) -> str:
        return f"${value:,.2f}"
