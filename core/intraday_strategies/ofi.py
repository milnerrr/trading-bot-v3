"""Order flow imbalance — Phase 4 live-paper only; bar proxy is smoke-test only."""

from __future__ import annotations

from typing import List, Optional

from core.intraday_strategies.context import StrategyContext
from core.regime_strategies import Signal


class OFIStrategyStub:
    """Requires live Alpaca order book; do not use 1m proxy for validation."""

    strategy_id = "ofi"
    required_timeframes: List[str] = ["1m"]
    allowed_regimes: List[str] = []

    def evaluate(self, context: StrategyContext) -> Optional[Signal]:
        return None
