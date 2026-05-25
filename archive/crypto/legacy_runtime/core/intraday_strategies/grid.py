"""Adaptive grid — Phase 3 (separate execution system; not in v1 rollout)."""

from __future__ import annotations

from typing import List, Optional

from core.intraday_strategies.context import StrategyContext
from core.regime_strategies import Signal


class GridStrategyStub:
    """Design GridController or grid_id position management before enabling."""

    strategy_id = "grid"
    required_timeframes: List[str] = []
    allowed_regimes: List[str] = []

    def evaluate(self, context: StrategyContext) -> Optional[Signal]:
        return None
