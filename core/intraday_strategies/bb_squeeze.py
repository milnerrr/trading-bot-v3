"""BB-Keltner squeeze breakout strategy."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import List, Optional

import pandas as pd

import config
from config import INTRADAY as INTRADAY_CFG
from core.fast_regime import FastRegimeName
from core.intraday_strategies.context import StrategyContext
from core.intraday_strategies.indicators import (
    atr as calc_atr,
    bollinger_bands,
    col,
    keltner_channel,
    rolling_vwap_24h,
    rsi as calc_rsi,
)
from core.intraday_strategies.metadata import (
    build_intraday_metadata,
    has_minimum_reward_after_fees,
)
from core.regime_strategies import Direction, Signal


class BBSqueezeStrategy:
    """Long-only volatility compression breakout using BB release from KC."""

    strategy_id = "bb_keltner_squeeze"
    cli_strategy_id = "bb_squeeze"
    required_timeframes: List[str] = ["5m"]
    allowed_regimes: List[str] = [
        FastRegimeName.BULL_TREND.value,
        FastRegimeName.VOLATILE_TRANSITION.value,
    ]

    def __init__(self, cfg: Optional[object] = None) -> None:
        self.cfg = cfg or INTRADAY_CFG.bb_keltner_squeeze

    @staticmethod
    def _finite(*values: float) -> bool:
        return all(pd.notna(v) for v in values)

    def evaluate(self, context: StrategyContext) -> Optional[Signal]:
        diag = context.extra.get("strategy_diagnostics")
        if diag is not None:
            diag.inc(self.strategy_id, "bars_checked")
        df = context.bars_5m
        min_bars = max(
            int(self.cfg.bb_period),
            int(self.cfg.kc_period),
            int(self.cfg.kc_atr_period),
            int(self.cfg.rsi_period),
            int(self.cfg.volume_lookback) + 1,
        ) + 2
        if df is None or len(df) < min_bars:
            return None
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

        high = col(df, "high")
        low = col(df, "low")
        close = col(df, "close")
        volume = col(df, "volume")
        bb = bollinger_bands(close, int(self.cfg.bb_period), float(self.cfg.bb_stddev))
        kc = keltner_channel(
            high,
            low,
            close,
            ema_window=int(self.cfg.kc_period),
            atr_window=int(self.cfg.kc_atr_period),
            atr_multiple=float(self.cfg.kc_atr_multiple),
        )
        atr_s = calc_atr(high, low, close, int(self.cfg.kc_atr_period))
        rsi_s = calc_rsi(close, int(self.cfg.rsi_period))

        bb_upper = float(bb["bb_upper"].iloc[-1])
        bb_middle = float(bb["bb_middle"].iloc[-1])
        bb_middle_prev = float(bb["bb_middle"].iloc[-2])
        bb_lower = float(bb["bb_lower"].iloc[-1])
        kc_upper = float(kc["kc_upper"].iloc[-1])
        kc_lower = float(kc["kc_lower"].iloc[-1])
        px = float(close.iloc[-1])
        atr_now = float(atr_s.iloc[-1])
        rsi_now = float(rsi_s.iloc[-1])
        if not self._finite(bb_upper, bb_middle, bb_lower, kc_upper, kc_lower, px, atr_now, rsi_now):
            return None
        if px <= 0.0 or atr_now <= 0.0:
            return None

        squeeze_on = (bb["bb_upper"] < kc["kc_upper"]) & (bb["bb_lower"] > kc["kc_lower"])
        prev_squeeze = bool(squeeze_on.iloc[-2])
        current_squeeze = bool(squeeze_on.iloc[-1])
        if prev_squeeze or current_squeeze:
            if diag is not None:
                diag.inc(self.strategy_id, "squeeze_on_seen")
        squeeze_released = prev_squeeze and not current_squeeze
        if not squeeze_released:
            return None
        if diag is not None:
            diag.inc(self.strategy_id, "squeeze_release_pass")
        if px <= bb_upper:
            return None
        if diag is not None:
            diag.inc(self.strategy_id, "close_above_upper_bb_pass")
        if rsi_now <= float(self.cfg.rsi_min):
            return None
        if diag is not None:
            diag.inc(self.strategy_id, "rsi_pass")
        vol_lookback = max(2, int(self.cfg.volume_lookback))
        avg_volume = float(volume.iloc[-(vol_lookback + 1):-1].mean())
        volume_multiple = float(volume.iloc[-1]) / max(avg_volume, 1e-9)
        if float(volume.iloc[-1]) <= float(self.cfg.volume_multiple) * max(avg_volume, 1e-9):
            return None
        if diag is not None:
            diag.inc(self.strategy_id, "volume_pass")
        atr_pct = atr_now / px
        if atr_pct < float(self.cfg.min_atr_pct):
            return None
        if diag is not None:
            diag.inc(self.strategy_id, "min_atr_pct_pass")

        if bool(getattr(self.cfg, "require_close_above_prior_high", False)) and px <= float(high.iloc[-2]):
            return None
        if bool(getattr(self.cfg, "require_bb_middle_slope_positive", False)) and bb_middle <= bb_middle_prev:
            return None
        if bool(getattr(self.cfg, "require_price_above_vwap", False)):
            vwap_now = float(rolling_vwap_24h(df).iloc[-1])
            if pd.isna(vwap_now) or px <= vwap_now:
                return None
        if diag is not None:
            diag.inc(self.strategy_id, "optional_confirmation_pass")

        stop = px - float(self.cfg.atr_stop_multiple) * atr_now
        if bool(getattr(self.cfg, "use_squeeze_base_stop", False)):
            stop = min(stop, float(low.iloc[-int(self.cfg.bb_period):].min()))
        tp = px + float(self.cfg.atr_tp_multiple) * atr_now
        if stop <= 0.0 or stop >= px or tp <= px:
            return None
        if diag is not None:
            diag.inc(self.strategy_id, "tp_distance_pass")
        edge = (tp - px) / px
        fee_rt = context.fee_assumptions.round_trip_fee_pct
        min_edge_mult = float(getattr(config.RISK, "min_expected_edge_vs_fees", 1.5))
        if not has_minimum_reward_after_fees(px, tp, fee_rt, min_edge_mult):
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

        bb_width = max(bb_upper - bb_lower, 0.0)
        kc_width = max(kc_upper - kc_lower, 0.0)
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
                f"BB-Keltner squeeze release: rsi={rsi_now:.1f} "
                f"volume_multiple={volume_multiple:.2f} regime={regime}"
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
                bb_width=bb_width,
                kc_width=kc_width,
                squeeze_on=prev_squeeze,
                current_squeeze_on=current_squeeze,
                squeeze_released=squeeze_released,
                rsi=rsi_now,
                volume_multiple=volume_multiple,
                atr=atr_now,
                atr_tp_multiple=float(self.cfg.atr_tp_multiple),
                atr_stop_multiple=float(self.cfg.atr_stop_multiple),
                min_atr_pct=float(self.cfg.min_atr_pct),
                max_hold_bars=int(getattr(self.cfg, "max_hold_bars", 48)),
                enable_trailing_atr=bool(getattr(self.cfg, "enable_trailing_atr", False)),
                trailing_atr_multiple=float(getattr(self.cfg, "trailing_atr_multiple", 1.5)),
                trail_after_atr_multiple=float(getattr(self.cfg, "trail_after_atr_multiple", 1.0)),
                orchestrator_size_multiplier=1.0,
            ),
        )
