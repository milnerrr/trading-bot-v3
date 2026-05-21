"""Intraday strategy orchestration — FastRegime + optional HMM overlay."""

from __future__ import annotations

import logging
from typing import Dict, List, Optional, Sequence

import pandas as pd

from config import INTRADAY as INTRADAY_CFG
from core.fast_regime import FastRegimeClassifier, FastRegimeName
from core.intraday_strategies.context import (
    CooldownState,
    FeeAssumptions,
    OpenPositionState,
    StrategyContext,
)
from core.intraday_strategies.bb_squeeze import BBSqueezeStrategy
from core.intraday_strategies.donchian_breakout import DonchianBreakoutStrategy
from core.intraday_strategies.ema_momentum import EMAMomentumStrategy
from core.intraday_strategies.indicators import resample_ohlcv
from core.intraday_strategies.vwap_mr import VWAPMeanReversionStrategy
from core.regime_strategies import Signal
from hmm_engine import RegimeState

logger = logging.getLogger(__name__)

STRATEGY_IDS = ("orchestrated", "vwap_mr", "ema_momentum", "bb_squeeze", "donchian_breakout", "all")


def _strategy_alias(strategy_id: str) -> str:
    sid = str(strategy_id).strip().lower()
    if sid == "bb_keltner_squeeze":
        return "bb_squeeze"
    return sid


class IntradayOrchestrator:
    def __init__(
        self,
        *,
        fast_regime: Optional[FastRegimeClassifier] = None,
        use_hmm_overlay: bool = True,
        strategy_filter: str = "orchestrated",
        enabled_strategies: Optional[Sequence[str]] = None,
        strategy_diagnostics: Optional[object] = None,
    ) -> None:
        self.fast = fast_regime or FastRegimeClassifier()
        self.use_hmm_overlay = bool(use_hmm_overlay)
        self.strategy_filter = _strategy_alias(strategy_filter)
        self._strategy_diagnostics = strategy_diagnostics
        if enabled_strategies is None:
            enabled = getattr(INTRADAY_CFG, "enabled_strategies", ("ema_momentum", "vwap_mr"))
        else:
            enabled = enabled_strategies
        self.enabled_strategies = {
            _strategy_alias(str(s)) for s in enabled if str(s).strip()
        }
        self._vwap = VWAPMeanReversionStrategy()
        self._ema = EMAMomentumStrategy()
        self._bb = BBSqueezeStrategy()
        self._donchian = DonchianBreakoutStrategy()
        self._cooldowns: Dict[str, CooldownState] = {}

    @property
    def strategy_diagnostics(self) -> Optional[object]:
        return self._strategy_diagnostics

    def _eligible_ids(self, active_regime: str) -> List[str]:
        if self.strategy_filter not in ("orchestrated", "all"):
            return [self.strategy_filter]
        if active_regime == FastRegimeName.BULL_TREND.value:
            return ["ema_momentum", "bb_squeeze", "donchian_breakout"]
        if active_regime == FastRegimeName.VOLATILE_TRANSITION.value:
            return ["bb_squeeze", "donchian_breakout"]
        if active_regime == FastRegimeName.BEAR_TREND.value:
            return ["vwap_mr", "ema_momentum"]
        if active_regime == FastRegimeName.RANGE_CRAB.value:
            return ["vwap_mr"]
        if self.strategy_filter == "all":
            return ["vwap_mr", "ema_momentum", "bb_squeeze", "donchian_breakout"]
        return []

    def _is_strategy_enabled(self, strategy_id: str) -> bool:
        sid = _strategy_alias(strategy_id)
        if sid not in self.enabled_strategies:
            return False
        if sid == "vwap_mr":
            return bool(getattr(self._vwap.cfg, "enabled", True))
        if sid == "ema_momentum":
            return bool(getattr(self._ema.cfg, "enabled", True))
        if sid == "bb_squeeze":
            return bool(getattr(self._bb.cfg, "enabled", True))
        if sid == "donchian_breakout":
            return bool(getattr(self._donchian.cfg, "enabled", True))
        return True

    def _apply_orchestrator_sizing(self, sig: Signal, active_regime: str) -> Signal:
        if str(getattr(sig, "strategy_name", "")) not in {
            BBSqueezeStrategy.strategy_id,
            DonchianBreakoutStrategy.strategy_id,
        }:
            return sig
        mult = 0.5 if active_regime == FastRegimeName.VOLATILE_TRANSITION.value else 1.0
        sig.position_size_pct *= mult
        sig.metadata = dict(sig.metadata or {})
        sig.metadata["fast_regime"] = active_regime
        sig.metadata["orchestrator_size_multiplier"] = mult
        if mult != 1.0:
            sig.reasoning = f"{sig.reasoning} | orchestrator size multiplier={mult:.2f}"
        return sig

    def _apply_hmm_overlay(self, sig: Signal, regime_state: Optional[RegimeState]) -> Signal:
        if not self.use_hmm_overlay or regime_state is None:
            return sig
        label = (regime_state.label or "").upper()
        defensive = {"CRASH", "STRONG_BEAR", "BEAR"}
        if label in defensive:
            sig.position_size_pct *= float(INTRADAY_CFG.hmm_defensive_size_mult)
            sig.reasoning = f"{sig.reasoning} | HMM defensive haircut"
        conf = float(getattr(regime_state, "probability", 1.0))
        if conf < float(INTRADAY_CFG.hmm_min_confidence):
            sig.position_size_pct *= 0.5
            sig.reasoning = f"{sig.reasoning} | HMM low confidence"
        return sig

    def generate_signals(
        self,
        symbol: str,
        bars_1m: pd.DataFrame,
        *,
        regime_state: Optional[RegimeState] = None,
        bars_5m: Optional[pd.DataFrame] = None,
        bars_1h: Optional[pd.DataFrame] = None,
        fee_assumptions: Optional[FeeAssumptions] = None,
        open_position: Optional[OpenPositionState] = None,
        bar_index: int = 0,
        bar_timestamp: Optional[object] = None,
        portfolio_equity: float = 100_000.0,
    ) -> List[Signal]:
        if bars_1m is None or len(bars_1m) < 30:
            return []
        b5 = bars_5m if bars_5m is not None and len(bars_5m) else resample_ohlcv(bars_1m, "5min")
        if len(b5) < 30:
            return []
        b1h = bars_1h
        if b1h is None or len(b1h) == 0:
            b1h = resample_ohlcv(bars_1m, "1h")

        state = self.fast.update(b5)
        active = state.active.value

        ctx = StrategyContext(
            symbol=symbol,
            bars_1m=bars_1m,
            bars_5m=b5,
            bars_1h=b1h if len(b1h) else None,
            fast_regime=active,
            fast_regime_raw=state.raw.value,
            hmm_state=regime_state,
            portfolio_equity=portfolio_equity,
            fee_assumptions=fee_assumptions or FeeAssumptions(),
            open_position=open_position,
            cooldown=self._cooldowns.get(symbol),
            bar_index=bar_index,
            bar_timestamp=bar_timestamp,
        )

        out: List[Signal] = []
        for sid in self._eligible_ids(active):
            if self.strategy_filter in ("orchestrated", "all") and not self._is_strategy_enabled(sid):
                continue
            sig: Optional[Signal] = None
            ctx.extra["strategy_diagnostics"] = self._strategy_diagnostics
            if sid == "vwap_mr":
                sig = self._vwap.evaluate(ctx)
            elif sid == "ema_momentum":
                sig = self._ema.evaluate(ctx)
            elif sid == "bb_squeeze":
                sig = self._bb.evaluate(ctx)
            elif sid == "donchian_breakout":
                sig = self._donchian.evaluate(ctx)
            if sig is not None:
                sig = self._apply_orchestrator_sizing(sig, active)
                sig = self._apply_hmm_overlay(sig, regime_state)
                out.append(sig)
        return out

    def record_stop_out(self, symbol: str, *, bars: int = 12) -> None:
        self._cooldowns[symbol] = CooldownState(
            strategy_id="",
            symbol=symbol,
            bars_remaining=bars,
        )
