"""EMA crossover momentum — Strategy 1."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import List, Optional

import pandas as pd

import config
from config import INTRADAY as INTRADAY_CFG
from core.fast_regime import FastRegimeName
from core.intraday_strategies.context import StrategyContext
from core.intraday_strategies.indicators import adx as calc_adx
from core.intraday_strategies.indicators import atr as calc_atr
from core.intraday_strategies.indicators import col, ema, rolling_vwap_24h
from core.intraday_strategies.ema_exits import projected_edge_pct
from core.intraday_strategies.metadata import (
    build_intraday_metadata,
    has_minimum_expected_edge,
    has_minimum_reward_after_fees,
)
from core.regime_strategies import Direction, Signal
from ta.trend import MACD


class EMAMomentumStrategy:
    strategy_id = "ema_momentum"
    required_timeframes: List[str] = ["5m"]
    allowed_regimes: List[str] = [
        FastRegimeName.BULL_TREND.value,
        FastRegimeName.BEAR_TREND.value,
    ]

    def __init__(self, cfg: Optional[object] = None) -> None:
        self.cfg = cfg or INTRADAY_CFG.ema_momentum

    def _bear_bounce_ok(self, context: StrategyContext, atr_now: float) -> bool:
        df1h = context.bars_1h
        if df1h is None or len(df1h) < 20:
            return False
        c = col(df1h, "close")
        vwap = rolling_vwap_24h(df1h)
        px = float(c.iloc[-1])
        vwap_now = float(vwap.iloc[-1])
        return px < vwap_now - float(self.cfg.bear_bounce_atr_multiple) * atr_now

    def evaluate(self, context: StrategyContext) -> Optional[Signal]:
        diag = context.extra.get("strategy_diagnostics")
        if diag is not None:
            diag.inc(self.strategy_id, "bars_checked")
        df = context.bars_5m
        if df is None or len(df) < 55:
            return None
        regime = context.fast_regime
        if regime == FastRegimeName.RANGE_CRAB.value:
            return None
        if regime == FastRegimeName.VOLATILE_TRANSITION.value:
            return None
        if regime in self.allowed_regimes:
            if diag is not None:
                diag.inc(self.strategy_id, "trend_regime_pass")
        if context.open_position is not None:
            if diag is not None:
                diag.inc(self.strategy_id, "existing_position_blocked")
            return None
        if context.cooldown is not None and context.cooldown.bars_remaining > 0:
            if diag is not None:
                diag.inc(self.strategy_id, "cooldown_blocked")
            return None

        h = col(df, "high")
        l = col(df, "low")
        c = col(df, "close")
        v = col(df, "volume")
        atr_s = calc_atr(h, l, c, 14)
        atr_now = float(atr_s.iloc[-1])
        adx_val = float(calc_adx(h, l, c, 14).iloc[-1])
        if adx_val <= float(self.cfg.adx_min):
            return None
        if diag is not None:
            diag.inc(self.strategy_id, "adx_pass")

        e9 = ema(c, int(self.cfg.ema_fast))
        e21 = ema(c, int(self.cfg.ema_slow))
        e50 = ema(c, int(self.cfg.ema_trend))
        if len(e9) < 2:
            return None
        cross_up = float(e9.iloc[-2]) <= float(e21.iloc[-2]) and float(e9.iloc[-1]) > float(e21.iloc[-1])
        if not cross_up:
            return None
        if diag is not None:
            diag.inc(self.strategy_id, "ema_cross_pass")
        px = float(c.iloc[-1])
        if px <= float(e50.iloc[-1]):
            return None
        if diag is not None:
            diag.inc(self.strategy_id, "ema50_pass")
        vol_lookback = max(2, int(getattr(self.cfg, "volume_lookback", 5)))
        vol_avg = float(v.iloc[-vol_lookback:-1].mean()) if len(v) >= vol_lookback else float(v.iloc[-1])
        if float(v.iloc[-1]) <= float(self.cfg.volume_multiple) * max(vol_avg, 1e-9):
            return None
        if diag is not None:
            diag.inc(self.strategy_id, "volume_pass")
        macd = MACD(close=c)
        if float(macd.macd_diff().iloc[-1]) <= 0:
            return None
        if diag is not None:
            diag.inc(self.strategy_id, "macd_pass")

        if regime == FastRegimeName.BEAR_TREND.value:
            if not bool(getattr(self.cfg, "allow_bear_bounce", True)):
                return None
            if not self._bear_bounce_ok(context, atr_now):
                return None
            if diag is not None:
                diag.inc(self.strategy_id, "bear_bounce_filter_pass")
        elif regime != FastRegimeName.BULL_TREND.value:
            return None

        stop = px - float(self.cfg.atr_stop_multiple) * atr_now
        exit_mode = str(getattr(self.cfg, "ema_exit_mode", "atr_tp")).strip().lower()
        fee_rt = context.fee_assumptions.round_trip_fee_pct
        min_edge_mult = float(getattr(config.RISK, "min_expected_edge_vs_fees", 1.5))
        fee_edge_mult = float(getattr(self.cfg, "fee_edge_atr_multiple", 2.0))

        if exit_mode == "atr_tp":
            tp = px + float(self.cfg.atr_tp_multiple) * atr_now
            if tp <= px:
                return None
            if diag is not None:
                diag.inc(self.strategy_id, "tp_distance_pass")
            edge = (tp - px) / px if px > 0 else 0.0
            if not has_minimum_reward_after_fees(px, tp, fee_rt, min_edge_mult):
                return None
        else:
            tp = None
            edge = projected_edge_pct(atr_now, px, fee_edge_mult)
            if edge <= 0:
                return None
            if diag is not None:
                diag.inc(self.strategy_id, "tp_distance_pass")
            if not has_minimum_expected_edge(edge, fee_rt, min_edge_mult):
                return None

        if diag is not None:
            diag.inc(self.strategy_id, "fee_edge_pass")
        ts = context.bar_timestamp or datetime.now(timezone.utc)
        if hasattr(ts, "to_pydatetime"):
            ts = ts.to_pydatetime()
        hmm_label = "unknown"
        if context.hmm_state is not None:
            hmm_label = str(getattr(context.hmm_state, "label", "unknown"))
        if diag is not None:
            diag.inc(self.strategy_id, "signal_emitted")

        return Signal(
            symbol=context.symbol,
            direction=Direction.LONG,
            confidence=0.7,
            entry_price=px,
            stop_loss=stop,
            take_profit=tp,
            position_size_pct=float(self.cfg.position_size_pct),
            leverage=1.0,
            regime_id=int(getattr(context.hmm_state, "state_id", -1) if context.hmm_state else -1),
            regime_name=hmm_label,
            regime_probability=float(getattr(context.hmm_state, "probability", 0.0) if context.hmm_state else 0.0),
            timestamp=ts if isinstance(ts, datetime) else datetime.now(timezone.utc),
            reasoning=f"EMA momentum: cross adx={adx_val:.1f} regime={regime}",
            strategy_name=self.strategy_id,
            metadata=build_intraday_metadata(
                intraday_strategy_id=self.strategy_id,
                fast_regime=regime,
                hmm_state=hmm_label,
                timeframe="5m",
                expected_edge_pct=edge,
                estimated_round_trip_fee_pct=fee_rt,
                cooldown_bars_after_stop=int(getattr(self.cfg, "cooldown_bars_after_stop", 6)),
                ema_exit_mode=exit_mode,
                trailing_atr_multiple=float(getattr(self.cfg, "trailing_atr_multiple", 1.5)),
            ),
        )
