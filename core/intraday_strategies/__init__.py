"""Intraday crypto strategies — shared contract and concrete implementations."""

from core.intraday_strategies.context import (
    CooldownState,
    FeeAssumptions,
    OpenPositionState,
    StrategyContext,
)
from core.intraday_strategies.donchian_breakout import DonchianBreakoutStrategy
from core.intraday_strategies.metadata import (
    REQUIRED_METADATA_KEYS,
    build_intraday_metadata,
    merge_intraday_metadata,
)
from core.intraday_strategies.protocol import IntradayStrategy

__all__ = [
    "CooldownState",
    "DonchianBreakoutStrategy",
    "FeeAssumptions",
    "IntradayStrategy",
    "OpenPositionState",
    "REQUIRED_METADATA_KEYS",
    "StrategyContext",
    "build_intraday_metadata",
    "merge_intraday_metadata",
]
