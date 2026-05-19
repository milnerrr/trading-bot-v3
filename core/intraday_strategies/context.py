"""Strategy evaluation context — bars and state available at bar time ``t``."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Optional

import pandas as pd

from hmm_engine import RegimeState


@dataclass
class FeeAssumptions:
    commission_pct_per_side: float = 0.0025
    slippage_pct: float = 0.0005

    @property
    def round_trip_fee_pct(self) -> float:
        return 2.0 * float(self.commission_pct_per_side)


@dataclass
class OpenPositionState:
    """Discrete position held by the backtest engine or live book."""

    strategy_id: str
    symbol: str
    entry_price: float
    qty: float
    stop_loss: float
    take_profit: Optional[float] = None
    entry_bar_index: int = 0
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class CooldownState:
    """Bars remaining before re-entry after a stop-out."""

    strategy_id: str
    symbol: str
    bars_remaining: int = 0
    last_stop_bar_index: int = -1


@dataclass
class StrategyContext:
    symbol: str
    bars_1m: pd.DataFrame
    bars_5m: pd.DataFrame
    bars_1h: Optional[pd.DataFrame] = None
    fast_regime: str = "Neutral"
    fast_regime_raw: str = "Neutral"
    hmm_state: Optional[RegimeState] = None
    portfolio_equity: float = 0.0
    portfolio_cash: float = 0.0
    fee_assumptions: FeeAssumptions = field(default_factory=FeeAssumptions)
    open_position: Optional[OpenPositionState] = None
    cooldown: Optional[CooldownState] = None
    bar_index: int = 0
    bar_timestamp: Optional[Any] = None
    # Extra keys for orchestrator (not part of minimal contract)
    extra: Dict[str, Any] = field(default_factory=dict)
