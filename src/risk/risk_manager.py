"""Risk gates and volatility-targeted sizing."""

from __future__ import annotations

import asyncio
import logging
from math import floor
from typing import Any


LOGGER = logging.getLogger(__name__)


class RiskManager:
    """Central order gate for all SPY bot entries and exits."""

    def __init__(
        self,
        config: dict[str, Any],
        alpaca_client: Any,
        order_manager: Any,
        notifier: Any | None = None,
    ) -> None:
        self.config = config
        self.alpaca_client = alpaca_client
        self.order_manager = order_manager
        self.notifier = notifier
        self.session_pnl_usd = 0.0
        self.session_trade_count = 0
        self.session_start_equity = 0.0
        self.is_halted = False
        self.current_position_symbol: str | None = None
        self.current_position_side: str | None = None
        self.current_position_entry_price: float | None = None
        self.current_position_qty: int = 0
        self.current_unrealized_pnl_usd: float = 0.0

    def initialise_session(self) -> None:
        self.session_pnl_usd = 0.0
        self.session_trade_count = 0
        self.session_start_equity = float(self.alpaca_client.get_equity())
        self.is_halted = False
        self.current_position_symbol = None
        self.current_position_side = None
        self.current_position_entry_price = None
        self.current_position_qty = 0
        self.current_unrealized_pnl_usd = 0.0

    def check_order(
        self,
        symbol: str,
        qty: int,
        side: str,
        notional_usd: float,
        is_exit: bool = False,
        vix_spot: float | None = None,
    ) -> tuple[bool, str]:
        """Validate an order proposal before it reaches the executor."""
        if qty <= 0:
            return self._reject("quantity must be positive", symbol, side, notional_usd)
        if notional_usd < 0:
            return self._reject("notional must be non-negative", symbol, side, notional_usd)
        if is_exit:
            return True, ""
        if self.is_halted:
            return self._reject("bot is halted for the current session", symbol, side, notional_usd)

        risk_cfg = self.config.get("risk_manager", {})
        if self._daily_loss_breached(risk_cfg):
            limit = self._daily_loss_limit_usd(risk_cfg)
            self.emergency_halt("daily_loss", limit_usd=limit)
            return self._reject("daily loss limit breached", symbol, side, notional_usd)

        emergency_vix = float(risk_cfg.get("emergency_stop_vix", 60.0))
        if vix_spot is not None and vix_spot >= emergency_vix:
            self.emergency_halt("vix_emergency", vix_spot=vix_spot, threshold=emergency_vix)
            return self._reject("VIX emergency stop breached", symbol, side, notional_usd)

        max_vix_entry = risk_cfg.get("max_vix_regime_entry")
        if vix_spot is not None and max_vix_entry is not None and vix_spot > float(max_vix_entry):
            return self._reject("VIX regime too high for entries", symbol, side, notional_usd)

        max_positions = int(risk_cfg.get("max_open_positions", 1))
        if len(self.alpaca_client.get_positions()) >= max_positions:
            return self._reject("maximum open position count reached", symbol, side, notional_usd)

        buying_power = float(self.alpaca_client.get_buying_power())
        if notional_usd > buying_power:
            return self._reject("insufficient buying power", symbol, side, notional_usd)

        max_position_size = risk_cfg.get("max_position_size_usd")
        if max_position_size is not None and notional_usd > float(max_position_size):
            return self._reject("maximum position size exceeded", symbol, side, notional_usd)

        return True, ""

    def calculate_position_size(
        self,
        equity: float,
        current_price: float,
        daily_vol: float,
        vix_spot: float,
    ) -> int:
        """Return share quantity for volatility-targeted sizing."""
        if equity <= 0 or current_price <= 0 or daily_vol <= 0:
            return 0

        sizing_cfg = self.config.get("position_sizing", {})
        risk_cfg = self.config.get("risk_manager", {})
        target_daily_vol_pct = float(sizing_cfg.get("target_daily_vol_pct", 2.0))
        target_notional = (equity * target_daily_vol_pct / 100.0) / daily_vol

        if vix_spot > float(risk_cfg.get("vix_elevated_threshold", 40.0)):
            target_notional *= float(risk_cfg.get("vix_elevated_size_multiplier", 1.5))

        max_leverage_notional = equity * float(sizing_cfg.get("max_leverage", 4.0))
        max_position_pct = sizing_cfg.get("max_position_pct_of_equity")
        if max_position_pct is not None:
            max_leverage_notional = min(max_leverage_notional, equity * float(max_position_pct))

        target_notional = min(target_notional, max_leverage_notional)
        max_position_size = risk_cfg.get("max_position_size_usd")
        if max_position_size is not None:
            target_notional = min(target_notional, float(max_position_size))

        return max(0, floor(target_notional / current_price))

    def update_pnl(self, realised_pnl_usd: float) -> None:
        self.session_pnl_usd += float(realised_pnl_usd)
        self.session_trade_count += 1

    def register_entry(self, symbol: str, side: str, entry_price: float, qty: int) -> None:
        """Record current trade state for intraday hard-stop and unrealised PnL checks."""
        side_lower = str(side).lower()
        if side_lower in {"buy", "long"}:
            canonical_side = "long"
        elif side_lower in {"sell", "short"}:
            canonical_side = "short"
        else:
            canonical_side = side_lower
        self.current_position_symbol = symbol
        self.current_position_side = canonical_side
        self.current_position_entry_price = float(entry_price)
        self.current_position_qty = int(abs(qty))
        self.current_unrealized_pnl_usd = 0.0

    def clear_entry(self, symbol: str | None = None) -> None:
        if symbol is not None and self.current_position_symbol not in {None, symbol}:
            return
        self.current_position_symbol = None
        self.current_position_side = None
        self.current_position_entry_price = None
        self.current_position_qty = 0
        self.current_unrealized_pnl_usd = 0.0

    def update_unrealized(self, current_price: float) -> None:
        if self.current_position_entry_price is None or self.current_position_qty <= 0:
            self.current_unrealized_pnl_usd = 0.0
            return
        entry_price = self.current_position_entry_price
        qty = self.current_position_qty
        if self.current_position_side == "short":
            self.current_unrealized_pnl_usd = qty * (entry_price - float(current_price))
            return
        self.current_unrealized_pnl_usd = qty * (float(current_price) - entry_price)

    def check_hard_stop(self, current_price: float, *, auto_close: bool = True) -> tuple[bool, str]:
        risk_cfg = self.config.get("risk_manager", {})
        hard_stop_pct = risk_cfg.get("hard_stop_pct")
        if hard_stop_pct is None:
            return False, ""
        hard_stop_pct = float(hard_stop_pct)
        if hard_stop_pct <= 0:
            return False, ""
        if self.current_position_entry_price is None or self.current_position_side is None:
            return False, ""
        trigger_mult = hard_stop_pct / 100.0
        entry_price = self.current_position_entry_price
        if self.current_position_side == "short":
            breached = float(current_price) >= (entry_price * (1.0 + trigger_mult))
        else:
            breached = float(current_price) <= (entry_price * (1.0 - trigger_mult))
        if not breached:
            return False, ""
        if auto_close:
            self._force_close_position("hard_stop")
        return True, "hard_stop"

    def check_daily_loss_intraday(self) -> tuple[bool, str]:
        if self.session_start_equity <= 0:
            return False, ""
        risk_cfg = self.config.get("risk_manager", {})
        if not self._daily_loss_breached(risk_cfg):
            return False, ""
        self.emergency_halt("daily_loss_intraday", limit_usd=self._daily_loss_limit_usd(risk_cfg))
        return True, "daily_loss_intraday"

    def _force_close_position(self, reason: str) -> None:
        try:
            try:
                self.order_manager.close_all_positions(reason=reason)
            except TypeError:
                self.order_manager.close_all_positions()
        except Exception:  # pragma: no cover - defensive broker isolation
            LOGGER.exception("Failed to close positions during forced close (%s)", reason)
        self.clear_entry(self.current_position_symbol)

    def get_session_summary(self) -> dict[str, Any]:
        return {
            "session_pnl": self.session_pnl_usd,
            "trade_count": self.session_trade_count,
            "is_halted": self.is_halted,
            "session_start_equity": self.session_start_equity,
        }

    def emergency_halt(
        self,
        reason: str,
        *,
        limit_usd: float | None = None,
        vix_spot: float | None = None,
        threshold: float | None = None,
    ) -> None:
        self.is_halted = True
        try:
            self.order_manager.close_all_positions()
        except Exception:  # pragma: no cover - defensive broker isolation
            LOGGER.exception("Failed to close positions during emergency halt")
        self.clear_entry(self.current_position_symbol)

        if self.notifier is None:
            return
        if reason in {"daily_loss", "daily_loss_intraday"}:
            risk_cfg = self.config.get("risk_manager", {})
            limit = limit_usd if limit_usd is not None else self._daily_loss_limit_usd(risk_cfg)
            self._fire_and_forget(
                self.notifier.daily_loss_halt(
                    self.session_pnl_usd + self.current_unrealized_pnl_usd,
                    -abs(limit),
                    self.session_start_equity,
                )
            )
        elif reason == "vix_emergency":
            self._fire_and_forget(self.notifier.vix_emergency(vix_spot, threshold))

    def _daily_loss_breached(self, risk_cfg: dict[str, Any]) -> bool:
        pct_limit = self._daily_loss_limit_usd(risk_cfg)
        absolute_limit = risk_cfg.get("max_daily_loss_absolute_usd")
        combined_pnl = self.session_pnl_usd + self.current_unrealized_pnl_usd
        if combined_pnl < -abs(pct_limit):
            return True
        if absolute_limit is not None and combined_pnl < -abs(float(absolute_limit)):
            return True
        return False

    def _daily_loss_limit_usd(self, risk_cfg: dict[str, Any]) -> float:
        max_daily_loss_pct = float(risk_cfg.get("max_daily_loss_pct", 2.0))
        return self.session_start_equity * max_daily_loss_pct / 100.0

    def _reject(self, reason: str, symbol: str, side: str, notional_usd: float) -> tuple[bool, str]:
        LOGGER.info("Risk rejected %s %s %.2f: %s", side, symbol, notional_usd, reason)
        if self.notifier is not None:
            self._fire_and_forget(self.notifier.risk_rejected(reason, symbol, side, notional_usd))
        return False, reason

    @staticmethod
    def _fire_and_forget(coro: Any) -> None:
        try:
            asyncio.create_task(coro)
        except RuntimeError:
            LOGGER.debug("No running event loop for risk notification")
