"""BB-Keltner squeeze breakout — Phase 2 expansion (stub until S1/S2 stable)."""

from __future__ import annotations

from typing import List, Optional

from core.intraday_strategies.context import StrategyContext
from core.regime_strategies import Signal


class BBSqueezeStrategy:
    """Placeholder; implement after VWAP MR + EMA momentum validation."""

    strategy_id = "bb_squeeze"
    required_timeframes: List[str] = ["5m", "15m"]
    allowed_regimes: List[str] = []

    def evaluate(self, context: StrategyContext) -> Optional[Signal]:
        return None
