"""Intraday strategy protocol."""

from __future__ import annotations

from typing import List, Optional, Protocol, runtime_checkable

from core.intraday_strategies.context import StrategyContext
from core.regime_strategies import Signal


@runtime_checkable
class IntradayStrategy(Protocol):
    strategy_id: str
    required_timeframes: List[str]
    allowed_regimes: List[str]

    def evaluate(self, context: StrategyContext) -> Optional[Signal]:
        ...
