"""VWAP mean reversion — Strategy 2."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import List, Optional  # noqa: F401 used by evaluate return

import pandas as pd

import config
from config import INTRADAY as INTRADAY_CFG
from core.fast_regime import FastRegimeName
from core.intraday_strategies.context import StrategyContext
from core.intraday_strategies.indicators import adx as calc_adx
from core.intraday_strategies.indicators import atr as calc_atr
from core.intraday_strategies.indicators import col, rolling_vwap_24h, z_score
from core.intraday_strategies.metadata import (
    build_intraday_metadata,
    has_minimum_reward_after_fees,
)
from core.regime_strategies import Direction, Signal


class VWAPMeanReversionStrategy:
    strategy_id = "vwap_mr"
    required_timeframes: List[str] = ["5m"]
    allowed_regimes: List[str] = [
        FastRegimeName.RANGE_CRAB.value,
        FastRegimeName.BEAR_TREND.value,
    ]

    def __init__(self, cfg: Optional[object] = None) -> None:
        self.cfg = cfg or INTRADAY_CFG.vwap_mr

    def evaluate(self, context: StrategyContext) -> Optional[Signal]:
        df = context.bars_5m
        if df is None or len(df) < 25:
            return None
        regime = context.fast_regime
        if regime == FastRegimeName.BULL_TREND.value:
            return None
        if regime == FastRegimeName.VOLATILE_TRANSITION.value:
            return None
        if regime not in self.allowed_regimes and regime != FastRegimeName.NEUTRAL.value:
            return None
        if context.open_position is not None:
            return None
        if context.cooldown is not None and context.cooldown.bars_remaining > 0:
            return None

        h = col(df, "high")
        l = col(df, "low")
        c = col(df, "close")
        atr_s = calc_atr(h, l, c, 14)
        atr_now = float(atr_s.iloc[-1])
        atr_mean = float(atr_s.rolling(20, min_periods=20).mean().iloc[-1])
        if atr_mean > 0 and atr_now > float(self.cfg.atr_pause_mult) * atr_mean:
            return None

        adx_val = float(calc_adx(h, l, c, 14).iloc[-1])
        if adx_val >= float(self.cfg.adx_max):
            return None

        vwap = rolling_vwap_24h(df)
        px = float(c.iloc[-1])
        vwap_now = float(vwap.iloc[-1])
        z = float(z_score(c, int(self.cfg.z_window)).iloc[-1])
        if px >= vwap_now or z > float(self.cfg.z_entry):
            return None
        if len(c) < 2 or float(c.iloc[-1]) <= float(c.iloc[-2]):
            return None

        stop = px - float(self.cfg.stop_atr_mult) * atr_now
        tp = vwap_now
        edge = max((tp - px) / px, 0.0) if px > 0 else 0.0
        fee_rt = context.fee_assumptions.round_trip_fee_pct
        min_edge_mult = float(getattr(config.RISK, "min_expected_edge_vs_fees", 1.5))
        if not has_minimum_reward_after_fees(px, tp, fee_rt, min_edge_mult):
            return None
        ts = context.bar_timestamp or datetime.now(timezone.utc)
        if hasattr(ts, "to_pydatetime"):
            ts = ts.to_pydatetime()
        hmm_label = "unknown"
        if context.hmm_state is not None:
            hmm_label = str(getattr(context.hmm_state, "label", "unknown"))

        return Signal(
            symbol=context.symbol,
            direction=Direction.LONG,
            confidence=0.65,
            entry_price=px,
            stop_loss=stop,
            take_profit=tp,
            position_size_pct=float(self.cfg.position_size_pct),
            leverage=1.0,
            regime_id=int(getattr(context.hmm_state, "state_id", -1) if context.hmm_state else -1),
            regime_name=hmm_label,
            regime_probability=float(getattr(context.hmm_state, "probability", 0.0) if context.hmm_state else 0.0),
            timestamp=ts if isinstance(ts, datetime) else datetime.now(timezone.utc),
            reasoning=f"VWAP MR: z={z:.2f} adx={adx_val:.1f} regime={regime}",
            strategy_name=self.strategy_id,
            metadata=build_intraday_metadata(
                intraday_strategy_id=self.strategy_id,
                fast_regime=regime,
                hmm_state=hmm_label,
                timeframe="5m",
                expected_edge_pct=edge,
                estimated_round_trip_fee_pct=fee_rt,
                cooldown_bars_after_stop=int(getattr(self.cfg, "cooldown_bars_after_stop", 12)),
            ),
        )
