"""Donchian / trading-range breakout strategy."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Dict, List, Optional

import pandas as pd

import config
from config import INTRADAY as INTRADAY_CFG
from core.fast_regime import FastRegimeName
from core.intraday_strategies.context import StrategyContext
from core.intraday_strategies.indicators import (
    atr as calc_atr,
    col,
    donchian_channel,
    ema,
    rolling_vwap_24h,
)
from core.intraday_strategies.metadata import (
    build_intraday_metadata,
    has_minimum_reward_after_fees,
)
from core.regime_strategies import Direction, Signal


@dataclass
class _StagedBreakout:
    level: float
    bar_index: int


class DonchianBreakoutStrategy:
    """Long-only range breakout using prior Donchian levels and fee-aware TP."""

    strategy_id = "donchian_breakout"
    required_timeframes: List[str] = ["5m"]
    allowed_regimes: List[str] = [
        FastRegimeName.BULL_TREND.value,
        FastRegimeName.VOLATILE_TRANSITION.value,
    ]

    def __init__(self, cfg: Optional[object] = None) -> None:
        self.cfg = cfg or INTRADAY_CFG.donchian_breakout
        self._staged: Dict[str, _StagedBreakout] = {}

    @staticmethod
    def _finite(*values: float) -> bool:
        return all(pd.notna(v) for v in values)

    def _trend_filter_pass(self, mode: str, px: float, vwap_now: float, ema50_now: float) -> bool:
        mode = str(mode or "vwap_or_ema50").strip().lower()
        if mode in ("none", "off", "false"):
            return True
        if mode == "vwap":
            return px > vwap_now
        if mode == "ema50":
            return px > ema50_now
        return px > vwap_now or px > ema50_now

    def _stop_loss(self, px: float, atr_now: float, breakout_level: float, donchian_mid: float) -> float:
        mode = str(getattr(self.cfg, "stop_mode", "atr_stop")).strip().lower()
        atr_stop = px - float(self.cfg.atr_stop_multiple) * atr_now
        if mode == "breakout_level_stop":
            return min(atr_stop, breakout_level - float(self.cfg.stop_buffer_atr) * atr_now)
        if mode == "donchian_mid_stop":
            return min(atr_stop, donchian_mid)
        return atr_stop

    def _should_confirm(self, context: StrategyContext, breakout_level: float, low_now: float, px: float) -> bool:
        mode = str(getattr(self.cfg, "confirmation_mode", "immediate_close")).strip().lower()
        key = context.symbol
        if mode == "immediate_close":
            return True

        staged = self._staged.get(key)
        if staged is not None:
            age = max(0, int(context.bar_index) - int(staged.bar_index))
            if mode == "next_bar_hold":
                self._staged.pop(key, None)
                return age == 1 and px > staged.level
            if mode == "retest_hold":
                if age > int(getattr(self.cfg, "retest_max_bars", 6)):
                    self._staged.pop(key, None)
                elif age >= 1 and low_now <= staged.level and px > staged.level:
                    self._staged.pop(key, None)
                    return True

        if px > breakout_level:
            self._staged[key] = _StagedBreakout(level=breakout_level, bar_index=int(context.bar_index))
        return False

    def evaluate(self, context: StrategyContext) -> Optional[Signal]:
        diag = context.extra.get("strategy_diagnostics")
        if diag is not None:
            diag.inc(self.strategy_id, "bars_checked")
        df = context.bars_5m
        current_pos = context.extra.get("current_pos")
        current_pos = int(current_pos) if current_pos is not None else None
        available_bars = (current_pos + 1) if current_pos is not None else (len(df) if df is not None else 0)
        min_bars = max(
            int(self.cfg.lookback_bars) + 1,
            int(self.cfg.atr_period) + int(self.cfg.atr_mean_period),
            int(self.cfg.volume_lookback) + 1,
            55,
        ) + 1
        if df is None or available_bars < min_bars:
            return None
        pos = min(current_pos, len(df) - 1) if current_pos is not None else -1

        regime = str(context.fast_regime)
        allowed = {str(r) for r in getattr(self.cfg, "allowed_regimes", tuple(self.allowed_regimes))}
        if regime not in allowed:
            return None
        if diag is not None:
            diag.inc(self.strategy_id, "regime_pass")
        if context.open_position is not None:
            if diag is not None:
                diag.inc(self.strategy_id, "existing_position_blocked")
            return None
        if context.cooldown is not None and context.cooldown.bars_remaining > 0:
            if diag is not None:
                diag.inc(self.strategy_id, "cooldown_blocked")
            return None

        prepared_indicators = context.extra.get("prepared_indicators") or {}
        high = prepared_indicators.get("high")
        if high is None:
            high = col(df, "high")
        low = prepared_indicators.get("low")
        if low is None:
            low = col(df, "low")
        close = prepared_indicators.get("close")
        if close is None:
            close = col(df, "close")
        volume = prepared_indicators.get("volume")
        if volume is None:
            volume = col(df, "volume")
        lookback_bars = int(self.cfg.lookback_bars)
        use_close_channel = bool(getattr(self.cfg, "use_close_channel", True))
        channel_key = f"donchian_{'close' if use_close_channel else 'high'}_{lookback_bars}"
        channel = prepared_indicators.get(channel_key)
        if channel is None:
            channel = donchian_channel(
                high,
                low,
                close,
                lookback_bars,
                use_close=use_close_channel,
            )
        breakout_level = float(channel["donchian_high"].iloc[pos])
        donchian_low = float(channel["donchian_low"].iloc[pos])
        donchian_mid = float(channel["donchian_mid"].iloc[pos])
        px = float(close.iloc[pos])
        if not self._finite(breakout_level, donchian_low, donchian_mid, px) or px <= 0.0:
            return None
        if diag is not None:
            diag.inc(self.strategy_id, "channel_ready")
        confirmation_mode = str(getattr(self.cfg, "confirmation_mode", "immediate_close")).strip().lower()
        staged = self._staged.get(context.symbol) if confirmation_mode != "immediate_close" else None
        if staged is None and px <= breakout_level:
            return None
        if staged is None and diag is not None:
            diag.inc(self.strategy_id, "breakout_pass")
        effective_breakout_level = float(staged.level) if staged is not None else breakout_level

        atr_period = int(self.cfg.atr_period)
        atr_s = prepared_indicators.get(f"atr_{atr_period}")
        if atr_s is None:
            atr_s = calc_atr(high, low, close, atr_period)
        atr_now = float(atr_s.iloc[pos])
        atr_mean_period = int(self.cfg.atr_mean_period)
        atr_mean_s = prepared_indicators.get(f"atr_{atr_period}_mean_{atr_mean_period}")
        if atr_mean_s is None:
            atr_mean_s = atr_s.rolling(atr_mean_period, min_periods=atr_mean_period).mean()
        atr_mean = float(atr_mean_s.iloc[pos])
        vwap_s = prepared_indicators.get("vwap_24h")
        if vwap_s is None:
            vwap_s = rolling_vwap_24h(df)
        vwap_now = float(vwap_s.iloc[pos])
        ema50_s = prepared_indicators.get("ema_50")
        if ema50_s is None:
            ema50_s = ema(close, 50)
        ema50_now = float(ema50_s.iloc[pos])
        if not self._finite(atr_now, atr_mean, vwap_now, ema50_now) or atr_now <= 0.0 or atr_mean <= 0.0:
            return None

        if not self._trend_filter_pass(str(self.cfg.trend_filter), px, vwap_now, ema50_now):
            return None
        if diag is not None:
            diag.inc(self.strategy_id, "trend_filter_pass")

        atr_ratio = atr_now / max(atr_mean, 1e-9)
        if atr_ratio < float(self.cfg.atr_expansion_min) or atr_ratio > float(self.cfg.atr_expansion_max):
            return None
        if diag is not None:
            diag.inc(self.strategy_id, "atr_expansion_pass")

        vol_lookback = max(2, int(self.cfg.volume_lookback))
        vol_ref_s = prepared_indicators.get(f"volume_median_{vol_lookback}")
        if vol_ref_s is not None:
            vol_ref = float(vol_ref_s.iloc[pos])
        else:
            vol_start = max(0, pos - vol_lookback)
            vol_ref = float(volume.iloc[vol_start:pos].median())
        volume_now = float(volume.iloc[pos])
        volume_multiple = volume_now / max(vol_ref, 1e-9)
        if volume_now < float(self.cfg.volume_multiple) * max(vol_ref, 1e-9):
            return None
        if diag is not None:
            diag.inc(self.strategy_id, "volume_pass")

        if not self._should_confirm(context, effective_breakout_level, float(low.iloc[pos]), px):
            return None
        if diag is not None:
            diag.inc(self.strategy_id, "confirmation_pass")

        stop = self._stop_loss(px, atr_now, effective_breakout_level, donchian_mid)
        exit_mode = str(getattr(self.cfg, "exit_mode", "atr_tp")).strip().lower()
        tp = px + float(self.cfg.atr_tp_multiple) * atr_now
        if exit_mode == "donchian_mid_exit":
            tp = px + max(px - donchian_mid, float(self.cfg.atr_tp_multiple) * atr_now)
        if stop <= 0.0 or stop >= px or tp <= px:
            return None
        if diag is not None:
            diag.inc(self.strategy_id, "tp_distance_pass")

        edge = (tp - px) / px
        fee_rt = context.fee_assumptions.round_trip_fee_pct
        min_edge_mult = float(getattr(config.RISK, "min_expected_edge_vs_fees", 1.5))
        if not has_minimum_reward_after_fees(px, tp, fee_rt, min_edge_mult):
            if diag is not None:
                diag.inc(self.strategy_id, "fee_edge_rejected")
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

        channel_width = max(effective_breakout_level - donchian_low, 0.0)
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
            reasoning=(
                f"Donchian breakout: close={px:.2f} level={effective_breakout_level:.2f} "
                f"atr_ratio={atr_ratio:.2f} volume_multiple={volume_multiple:.2f} regime={regime}"
            ),
            strategy_name=self.strategy_id,
            metadata=build_intraday_metadata(
                intraday_strategy_id=self.strategy_id,
                fast_regime=regime,
                hmm_state=hmm_label,
                timeframe="5m",
                expected_edge_pct=edge,
                estimated_round_trip_fee_pct=fee_rt,
                cooldown_bars_after_stop=int(getattr(self.cfg, "cooldown_bars_after_stop", 12)),
                breakout_level=effective_breakout_level,
                lookback_bars=int(self.cfg.lookback_bars),
                use_close_channel=bool(getattr(self.cfg, "use_close_channel", True)),
                donchian_low=donchian_low,
                donchian_mid=donchian_mid,
                channel_width=channel_width,
                atr=atr_now,
                atr_mean=atr_mean,
                atr_expansion_ratio=atr_ratio,
                atr_stop_multiple=float(self.cfg.atr_stop_multiple),
                atr_tp_multiple=float(self.cfg.atr_tp_multiple),
                volume_multiple=volume_multiple,
                trend_filter=str(self.cfg.trend_filter),
                confirmation_mode=str(self.cfg.confirmation_mode),
                stop_mode=str(self.cfg.stop_mode),
                exit_mode=str(self.cfg.exit_mode),
                max_hold_bars=int(getattr(self.cfg, "max_hold_bars", 96)),
                enable_trailing_atr=bool(getattr(self.cfg, "enable_trailing_atr", False)),
                trailing_atr_multiple=float(getattr(self.cfg, "trailing_atr_multiple", 1.5)),
                trail_after_atr_multiple=float(getattr(self.cfg, "trail_after_atr_multiple", 1.0)),
                orchestrator_size_multiplier=1.0,
            ),
        )
