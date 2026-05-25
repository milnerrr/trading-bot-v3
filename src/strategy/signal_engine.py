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
    ) -> tuple[bool, str]:
        """Return whether an open position should close and why."""
        position_side = self._position_side(existing_position)
        if position_side is None:
            return False, ""

        session_vwap = vwap if vwap is not None else self.vwap_calculator.get_vwap()
        if position_side == "long":
            floor_values = [float(boundaries["lower"])]
            if session_vwap is not None:
                floor_values.append(float(session_vwap))
            if current_price < max(floor_values):
                reason = "vwap_exit" if session_vwap is not None and current_price < session_vwap else "boundary_stop"
                return True, reason

        if position_side == "short":
            ceiling_values = [float(boundaries["upper"])]
            if session_vwap is not None:
                ceiling_values.append(float(session_vwap))
            if current_price > min(ceiling_values):
                reason = "vwap_exit" if session_vwap is not None and current_price > session_vwap else "boundary_stop"
                return True, reason

        return False, ""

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
