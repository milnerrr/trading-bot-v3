"""Signal engine combining noise boundaries, VWAP exits, and regime gates."""

from __future__ import annotations

import asyncio
import logging
from typing import Any

from src.strategy.noise_boundary import LONG, NONE, SHORT
from src.utils.market_hours import is_signal_check_time, should_enter_today


LOGGER = logging.getLogger(__name__)


def vix_regime(vix_spot: float | None) -> str:
    if vix_spot is None:
        return "UNKNOWN"
    if vix_spot < 20:
        return "NORMAL"
    if vix_spot < 40:
        return "ELEVATED"
    if vix_spot < 60:
        return "EXTREME"
    return "EMERGENCY"


class SignalEngine:
    """Produces entry, reversal, and exit decisions."""

    def __init__(
        self,
        noise_calculator: Any,
        vwap_calculator: Any,
        risk_manager: Any,
        executor: Any | None = None,
        config: dict[str, Any] | None = None,
        notifier: Any | None = None,
    ) -> None:
        self.noise_calculator = noise_calculator
        self.vwap_calculator = vwap_calculator
        self.risk_manager = risk_manager
        self.executor = executor
        self.config = config or {}
        self.notifier = notifier
        self._last_regime: str | None = None
        self._position_breach_counters: dict[str, int] = {}

    def evaluate_entry_signal(
        self,
        current_price: float,
        current_time: Any,
        boundaries: dict[str, float],
        existing_position: Any | None,
        vix_spot: float | None = None,
    ) -> str:
        """Return an actionable entry signal, reversal signal, or NONE."""
        if getattr(self.risk_manager, "is_halted", False):
            return NONE
        if not is_signal_check_time(current_time) or not should_enter_today(current_time):
            return NONE

        risk_cfg = self.config.get("risk_manager", {})
        emergency_stop_vix = float(risk_cfg.get("emergency_stop_vix", 60.0))
        if vix_spot is not None and vix_spot > emergency_stop_vix:
            return NONE

        self._notify_regime_change(vix_spot)
        raw_signal = self.noise_calculator.check_signal(current_price, boundaries)
        if raw_signal == NONE:
            return NONE

        position_side = self._position_side(existing_position)
        if raw_signal == LONG:
            if position_side == "long":
                return NONE
            signal = "REVERSE_LONG" if position_side == "short" else LONG
        elif raw_signal == SHORT:
            if position_side == "short":
                return NONE
            signal = "REVERSE_SHORT" if position_side == "long" else SHORT
        else:
            signal = NONE

        if signal != NONE and self.notifier is not None:
            self._fire_and_forget(
                self.notifier.signal_fired(
                    raw_signal,
                    current_price,
                    boundaries["upper"],
                    boundaries["lower"],
                    vix_spot,
                )
            )
        return signal

    def evaluate_exit_signal(
        self,
        current_price: float,
        existing_position: Any | None,
        boundaries: dict[str, float],
        vwap: float | None = None,
        current_time: Any | None = None,
        hard_stop_triggered: bool = False,
    ) -> tuple[bool, str, bool]:
        """Return whether an open position should close and why."""
        position_side = self._position_side(existing_position)
        if position_side is None:
            return False, "", False

        if hard_stop_triggered:
            self._set_breach_counter(existing_position, 0)
            return True, "hard_stop", False

        session_vwap = vwap if vwap is not None else self.vwap_calculator.get_vwap()
        confirmation_bars = self._boundary_exit_confirmation_bars()
        min_holding_minutes = self._min_holding_minutes()
        entry_price = self._entry_price(existing_position)

        should_take_profit = self._vwap_take_profit_enabled() and self._vwap_take_profit_triggered(
            current_price=current_price,
            session_vwap=session_vwap,
            position_side=position_side,
            entry_price=entry_price,
        )
        if should_take_profit:
            self._set_breach_counter(existing_position, 0)
            return True, "vwap_take_profit", True

        boundary_breached = False
        crossed_session_vwap = False
        if position_side == "long":
            floor_values = [float(boundaries["lower"])]
            if session_vwap is not None:
                floor_values.append(float(session_vwap))
            threshold = max(floor_values)
            boundary_breached = current_price < threshold
            crossed_session_vwap = session_vwap is not None and current_price < float(session_vwap)

        elif position_side == "short":
            ceiling_values = [float(boundaries["upper"])]
            if session_vwap is not None:
                ceiling_values.append(float(session_vwap))
            threshold = min(ceiling_values)
            boundary_breached = current_price > threshold
            crossed_session_vwap = session_vwap is not None and current_price > float(session_vwap)

        breach_count = self._next_breach_counter(existing_position, boundary_breached)
        if not boundary_breached:
            return False, "", False

        if breach_count < confirmation_bars:
            return False, "", False

        if not self._min_holding_satisfied(existing_position, current_time, min_holding_minutes):
            return False, "", False

        return True, "boundary_exit", crossed_session_vwap

    def _vwap_take_profit_enabled(self) -> bool:
        tp_cfg = self.config.get("vwap_take_profit", {})
        return bool(tp_cfg.get("enabled", True))

    def _vwap_tp_min_profit_pct(self) -> float:
        engine_cfg = self.config.get("signal_engine", {})
        return max(float(engine_cfg.get("vwap_tp_min_profit_pct", 0.15)), 0.0)

    def _entry_price(self, existing_position: Any | None) -> float | None:
        if existing_position is not None:
            direct_entry = getattr(existing_position, "avg_entry_price", None)
            if direct_entry is None:
                direct_entry = getattr(existing_position, "entry_price", None)
            if direct_entry is not None:
                return float(direct_entry)
        fallback_entry = getattr(self.risk_manager, "current_position_entry_price", None)
        if fallback_entry is None:
            return None
        return float(fallback_entry)

    def _vwap_take_profit_triggered(
        self,
        *,
        current_price: float,
        session_vwap: float | None,
        position_side: str,
        entry_price: float | None,
    ) -> bool:
        if session_vwap is None or entry_price is None:
            return False

        if position_side == "long":
            in_profit = current_price > entry_price
            crossed_take_profit_line = current_price >= float(session_vwap)
            profit_pct = ((current_price / entry_price) - 1.0) * 100.0
        else:
            in_profit = current_price < entry_price
            crossed_take_profit_line = current_price <= float(session_vwap)
            profit_pct = ((entry_price - current_price) / entry_price) * 100.0

        if not in_profit or not crossed_take_profit_line:
            return False

        return profit_pct >= self._vwap_tp_min_profit_pct()

    def _boundary_exit_confirmation_bars(self) -> int:
        engine_cfg = self.config.get("signal_engine", {})
        value = int(engine_cfg.get("boundary_exit_confirmation_bars", 1))
        return max(value, 1)

    def _min_holding_minutes(self) -> int:
        engine_cfg = self.config.get("signal_engine", {})
        value = int(engine_cfg.get("min_holding_minutes", 0))
        return max(value, 0)

    def _min_holding_satisfied(self, existing_position: Any | None, current_time: Any | None, min_minutes: int) -> bool:
        if min_minutes <= 0:
            return True
        if existing_position is None or current_time is None:
            return True
        entry_time = getattr(existing_position, "entry_time", None)
        if entry_time is None:
            return True
        hold_minutes = (current_time - entry_time).total_seconds() / 60.0
        return hold_minutes >= min_minutes

    def _position_key(self, existing_position: Any | None) -> str:
        symbol = getattr(existing_position, "symbol", None)
        side = self._position_side(existing_position) or "unknown"
        if symbol:
            return f"{symbol}:{side}"
        return f"position:{id(existing_position)}:{side}"

    def _get_breach_counter(self, existing_position: Any | None) -> int:
        if existing_position is None:
            return 0
        value = getattr(existing_position, "consecutive_boundary_breach_bars", None)
        if value is not None:
            return int(value)
        return int(self._position_breach_counters.get(self._position_key(existing_position), 0))

    def _set_breach_counter(self, existing_position: Any | None, value: int) -> None:
        if existing_position is None:
            return
        key = self._position_key(existing_position)
        self._position_breach_counters[key] = int(value)
        try:
            setattr(existing_position, "consecutive_boundary_breach_bars", int(value))
        except (AttributeError, TypeError):
            LOGGER.debug("Unable to set breach counter directly on position object")

    def _next_breach_counter(self, existing_position: Any | None, boundary_breached: bool) -> int:
        if existing_position is None:
            return 0
        current = self._get_breach_counter(existing_position)
        updated = current + 1 if boundary_breached else 0
        self._set_breach_counter(existing_position, updated)
        return updated

    def _notify_regime_change(self, vix_spot: float | None) -> None:
        regime = vix_regime(vix_spot)
        if self.notifier is None:
            self._last_regime = regime
            return
        if self._last_regime is not None and regime != self._last_regime:
            self._fire_and_forget(self.notifier.regime_change(vix_spot, self._last_regime, regime))
        self._last_regime = regime

    @staticmethod
    def _position_side(position: Any | None) -> str | None:
        if position is None:
            return None
        side = str(getattr(position, "side", "")).lower()
        if side in {"long", "buy"}:
            return "long"
        if side in {"short", "sell"}:
            return "short"
        qty = getattr(position, "qty", None)
        if qty is not None:
            return "short" if float(qty) < 0 else "long"
        return None

    @staticmethod
    def _fire_and_forget(coro: Any) -> None:
        try:
            asyncio.create_task(coro)
        except RuntimeError:
            LOGGER.debug("No running event loop for notification task")
