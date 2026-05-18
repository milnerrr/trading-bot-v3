"""Volatility-ranked regime strategies — sizing from HMM vol classification, not return labels.

Tunable parameters live in :mod:`config` (``STRATEGY``, ``HMM``): each nested dataclass documents
**Operator levers** in its docstring — edit values there rather than hunting inline markers in this file.
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Dict, List, Mapping, Optional, Tuple, Type

import pandas as pd
from ta.trend import EMAIndicator
from ta.volatility import AverageTrueRange

from config import EXECUTION as EXECUTION_CFG
from config import HMM as HMM_CFG
from config import STRATEGY as STRATEGY_CFG
from hmm_engine import REGIME_LABELS_BY_COUNT, RegimeInfo, RegimeState

logger = logging.getLogger(__name__)

_UNCERTAINTY_NOTE = "[UNCERTAINTY - size halved]"
_SHOCK_NOTE = "[SHOCK - defensive cap]"

# Deprecated aliases: mirror STRATEGY.regime_routing at import (prefer config.STRATEGY.regime_routing for edits).
DEFENSIVE_LABELS = frozenset(STRATEGY_CFG.regime_routing.defensive_label_set)
CRASH_LABELS = frozenset(STRATEGY_CFG.regime_routing.crash_label_set)


def detect_shock(bars: pd.DataFrame, cfg: Any) -> Dict[str, Any]:
    """Detect intra-bar / short-window shock on raw OHLCV.

    Returns dict with ``triggered`` bool plus the individual flags and the magnitudes
    so callers can log / test the trigger that fired.

    Shock thresholds: see ``ShockDetectorConfig`` operator-levers docstring in :mod:`config`.
    """
    shock = cfg.shock
    out: Dict[str, Any] = {
        "triggered": False,
        "neg_return": False,
        "range_spike": False,
        "vol_ratio_spike": False,
        "last_return": 0.0,
        "last_range_pct": 0.0,
        "vol_ratio": 0.0,
    }
    if bars is None or len(bars) < 2:
        return out
    c = _col(bars, "close")
    h = _col(bars, "high")
    low = _col(bars, "low")
    last_close = float(c.iloc[-1])
    prev_close = float(c.iloc[-2])
    last_ret = (last_close - prev_close) / prev_close if prev_close > 0 else 0.0
    last_range_pct = (float(h.iloc[-1]) - float(low.iloc[-1])) / last_close if last_close > 0 else 0.0
    out["last_return"] = float(last_ret)
    out["last_range_pct"] = float(last_range_pct)

    if last_ret <= float(shock.shock_return_threshold):
        out["neg_return"] = True
    if last_range_pct >= float(shock.shock_range_threshold):
        out["range_spike"] = True

    short_n = int(shock.shock_vol_window_short)
    long_n = int(shock.shock_vol_window_long)
    if len(c) > long_n + 1:
        rets = c.pct_change().dropna()
        if len(rets) >= long_n:
            short_std = float(rets.iloc[-short_n:].std(ddof=0))
            long_std = float(rets.iloc[-long_n:].std(ddof=0))
            if long_std > 0:
                ratio = short_std / long_std
                out["vol_ratio"] = float(ratio)
                if ratio >= float(shock.shock_vol_ratio_threshold):
                    out["vol_ratio_spike"] = True

    out["triggered"] = bool(out["neg_return"] or out["range_spike"] or out["vol_ratio_spike"])
    return out


def passes_dip_gate(
    df: pd.DataFrame,
    regime_name: str,
    cfg: Any,
) -> Tuple[bool, Dict[str, Any]]:
    """Return (allowed, info). When entry_mode.mode != 'dip', always allowed.

    Dip rule: price must be at least dip_atr_mult * ATR below the rolling
    dip_lookback_bars high AND (if dip_require_daily_trend) above daily EMA50.
    """
    em = getattr(cfg, "entry_mode", None)
    info: Dict[str, Any] = {"mode": getattr(em, "mode", "breakout")}
    if em is None or str(em.mode).lower() != "dip":
        return True, info

    allowed = {x.upper() for x in em.dip_allowed_regimes}
    if (regime_name or "").upper() not in allowed:
        info["reason"] = "regime_not_in_dip_allowlist"
        return False, info

    c = _col(df, "close")
    h = _col(df, "high")
    low = _col(df, "low")
    ind = cfg.indicators
    if len(c) < max(ind.atr_window + 1, em.dip_lookback_bars):
        info["reason"] = "insufficient_bars"
        return False, info

    atr = _atr(h, low, c, ind.atr_window).iloc[-1]
    if not (atr > 0):
        info["reason"] = "atr_unavailable"
        return False, info

    px = float(c.iloc[-1])
    rolling_high = float(h.iloc[-int(em.dip_lookback_bars) :].max())
    pullback = rolling_high - px
    required = float(em.dip_atr_mult) * float(atr)
    info.update(
        {
            "px": px,
            "rolling_high": rolling_high,
            "pullback": pullback,
            "required_pullback": required,
            "atr": float(atr),
        }
    )

    if pullback < required:
        info["reason"] = "insufficient_pullback"
        return False, info

    if em.dip_require_daily_trend:
        try:
            daily_close = c.resample("1D").last().dropna()
        except Exception:
            daily_close = c
        if len(daily_close) >= 50:
            ema50 = _ema(daily_close, 50).iloc[-1]
            info["daily_ema50"] = float(ema50)
            if px <= float(ema50):
                info["reason"] = "below_daily_ema50"
                return False, info

    return True, info


class Direction(str, Enum):
    LONG = "LONG"
    SHORT = "SHORT"
    FLAT = "FLAT"


@dataclass
class Signal:
    symbol: str
    direction: Direction
    confidence: float
    entry_price: float
    stop_loss: float
    position_size_pct: float
    leverage: float
    regime_id: int
    regime_name: str
    regime_probability: float
    timestamp: datetime
    reasoning: str
    strategy_name: str
    take_profit: Optional[float] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


def _ema(close: pd.Series, window: int) -> pd.Series:
    return EMAIndicator(close=close, window=window).ema_indicator()


def _atr(high: pd.Series, low: pd.Series, close: pd.Series, window: int) -> pd.Series:
    return AverageTrueRange(high=high, low=low, close=close, window=window).average_true_range()


def _require_ohlcv(bars: pd.DataFrame, min_rows: int) -> bool:
    if bars is None or len(bars) < min_rows:
        return False
    cols = {str(c).lower() for c in bars.columns}
    return {"open", "high", "low", "close", "volume"}.issubset(cols)


def _col(df: pd.DataFrame, name: str) -> pd.Series:
    colmap = {str(c).lower(): c for c in df.columns}
    return df[colmap[name]].astype(float)


def allocation_delta_exceeds_rebalance(
    current_pct: float,
    target_pct: float,
    threshold: Optional[float] = None,
) -> bool:
    """True when |target − current| exceeds rebalance band (default ``STRATEGY.rebalance.rebalance_threshold``)."""
    thr = float(threshold if threshold is not None else STRATEGY_CFG.rebalance.rebalance_threshold)
    return abs(float(target_pct) - float(current_pct)) > thr


def apply_regime_allocation_cap(
    target_pct: float,
    regime_label: Optional[str],
    cap_cfg: Optional[Any] = None,
) -> Tuple[float, Optional[float]]:
    """Clamp a target allocation to the per-regime cap; never raise it.

    Returns ``(capped_pct, cap_applied_or_None)``. ``cap_applied_or_None`` is the cap
    value when the cap actively reduced ``target_pct`` (so callers can log/test),
    else ``None``. A non-positive ``target_pct`` is preserved (explicit exit / FLAT).
    """
    try:
        t = float(target_pct)
    except (TypeError, ValueError):
        return 0.0, None
    if t <= 0.0:
        return t, None
    cfg = cap_cfg if cap_cfg is not None else getattr(STRATEGY_CFG, "regime_allocation_cap", None)
    if cfg is None:
        return t, None
    cap = cfg.cap_for_label(regime_label)
    if cap is None:
        return t, None
    cap_f = float(cap)
    if t > cap_f:
        return cap_f, cap_f
    return t, None


def compute_take_profit(
    entry_px: float,
    stop_px: float,
    atr: float,
    bucket: str,
    direction: "Direction",
    *,
    execution_cfg: Optional[Any] = None,
) -> Optional[float]:
    """Compute a take-profit price for a new signal.

    Modes (from ``EXECUTION.take_profit_mode``):
      - ``off``: returns ``None`` (no TP attached — legacy behaviour).
      - ``atr``: entry ± (bucket-specific ATR multiplier) × ATR.
      - ``rr``: entry ± reward-to-risk multiple × |entry − stop|.

    For LONG: TP > entry. For SHORT: TP < entry. Returns ``None`` if the
    computation produces a non-positive or non-finite TP (e.g. zero ATR before
    warmup, or stop on the wrong side of entry).
    """
    if execution_cfg is not None:
        cfg = execution_cfg
    else:
        # Resolve via the live config module so importlib.reload(config) in
        # tests/CLI flips are reflected without stale module captures.
        import config as _live_config
        cfg = getattr(_live_config, "EXECUTION", EXECUTION_CFG)
    mode = str(getattr(cfg, "take_profit_mode", "atr") or "atr").lower()
    if mode == "off":
        return None
    is_long = (direction == Direction.LONG) if isinstance(direction, Direction) else (str(direction).upper() == "LONG")

    if mode == "rr":
        rr = float(getattr(cfg, "take_profit_rr_multiple", 2.0))
        risk = abs(float(entry_px) - float(stop_px))
        if risk <= 0.0:
            return None
        tp = float(entry_px) + rr * risk if is_long else float(entry_px) - rr * risk
    else:  # default: atr
        bucket_key = (bucket or "mid_vol").lower()
        if bucket_key == "low_vol":
            mult = float(getattr(cfg, "tp_atr_mult_low_vol_bucket", 3.0))
        elif bucket_key == "high_vol":
            mult = float(getattr(cfg, "tp_atr_mult_high_vol_bucket", 2.0))
        else:
            mult = float(getattr(cfg, "tp_atr_mult_mid_vol_bucket", 2.5))
        try:
            atr_f = float(atr)
        except (TypeError, ValueError):
            return None
        if not (atr_f > 0.0):
            return None
        tp = float(entry_px) + mult * atr_f if is_long else float(entry_px) - mult * atr_f

    if not (tp > 0.0):
        return None
    # Sanity: TP must be on the profitable side of entry.
    if is_long and tp <= float(entry_px):
        return None
    if (not is_long) and tp >= float(entry_px):
        return None
    return float(tp)


class BaseStrategy(ABC):
    """Volatility bucket strategy — uses bars + regime state only (labels ignored for sizing)."""

    name: str = "BaseStrategy"

    def __init__(self, strategy_cfg: Optional[Any] = None) -> None:
        self.cfg = strategy_cfg if strategy_cfg is not None else STRATEGY_CFG

    @abstractmethod
    def generate_signal(
        self,
        symbol: str,
        bars: pd.DataFrame,
        regime_state: RegimeState,
        *,
        regime_name: str,
    ) -> Optional[Signal]:
        ...

    def _base_confidence(self, regime_state: RegimeState) -> float:
        sid = int(regime_state.state_id)
        if 0 <= sid < len(regime_state.state_probabilities):
            return float(regime_state.state_probabilities[sid])
        return float(regime_state.probability)


class LowVolBullStrategy(BaseStrategy):
    """Lowest volatility third — full allocation, modest leverage, structured stop."""

    name = "LowVolBullStrategy"

    def generate_signal(
        self,
        symbol: str,
        bars: pd.DataFrame,
        regime_state: RegimeState,
        *,
        regime_name: str,
    ) -> Optional[Signal]:
        ind = self.cfg.indicators
        bs = self.cfg.bucket_stops
        if not _require_ohlcv(bars, ind.min_ohlcv_bars):
            return None
        allowed, dip_info = passes_dip_gate(bars, regime_name, self.cfg)
        if not allowed:
            return None
        h, low, c = _col(bars, "high"), _col(bars, "low"), _col(bars, "close")
        atr = _atr(h, low, c, ind.atr_window).iloc[-1]
        ema_line = _ema(c, ind.ema_window).iloc[-1]
        px = float(c.iloc[-1])
        stop_from_price = px - float(bs.low_vol_stop_price_atr_mult) * atr
        stop_from_ema = float(ema_line) - float(bs.low_vol_stop_ema_atr_mult) * atr
        stop = float(max(stop_from_price, stop_from_ema))

        conf = self._base_confidence(regime_state)
        alloc = self.cfg.allocation
        lev_pol = self.cfg.leverage
        alloc_pct = min(float(alloc.low_vol_allocation), 1.0)
        lev_req = float(lev_pol.low_vol_leverage)
        allow_lev = bool(lev_pol.allow_low_vol_leverage)
        min_conf_for_lev = float(lev_pol.leverage_min_confidence)
        if allow_lev and conf >= min_conf_for_lev and lev_req > 1.0:
            lev = lev_req
        else:
            lev = 1.0
        tp = compute_take_profit(px, stop, float(atr), "low_vol", Direction.LONG)
        reason = (
            f"{self.name}: low-vol bucket — alloc={alloc_pct:.0%}, lev={lev}x; "
            f"stop=max(px-{bs.low_vol_stop_price_atr_mult:g}ATR, EMA-{bs.low_vol_stop_ema_atr_mult:g}ATR)={stop:.4f}"
            + (f"; tp={tp:.4f}" if tp is not None else "; tp=off")
        )
        return self._pack_signal(
            symbol,
            bars,
            regime_state,
            regime_name,
            conf,
            alloc_pct,
            lev,
            stop,
            tp,
            px,
            reason,
            dip_info,
        )

    def _pack_signal(
        self,
        symbol: str,
        bars: pd.DataFrame,
        regime_state: RegimeState,
        regime_name: str,
        conf: float,
        alloc: float,
        lev: float,
        stop: float,
        take_profit: Optional[float],
        px: float,
        reasoning: str,
        dip_info: Dict[str, Any],
    ) -> Signal:
        ts = bars.index[-1]
        if hasattr(ts, "to_pydatetime"):
            ts_dt = ts.to_pydatetime()
            if ts_dt.tzinfo is None:
                ts_dt = ts_dt.replace(tzinfo=timezone.utc)
        else:
            ts_dt = datetime.now(timezone.utc)
        return Signal(
            symbol=symbol,
            direction=Direction.LONG,
            confidence=conf,
            entry_price=px,
            stop_loss=stop,
            take_profit=take_profit,
            position_size_pct=alloc,
            leverage=lev,
            regime_id=int(regime_state.state_id),
            regime_name=regime_name,
            regime_probability=conf,
            timestamp=ts_dt if isinstance(ts_dt, datetime) else datetime.now(timezone.utc),
            reasoning=reasoning,
            strategy_name=self.name,
            metadata={"bucket": "low_vol", "entry_mode": self.cfg.entry_mode.mode, **dip_info},
        )


class MidVolCautiousStrategy(BaseStrategy):
    """Middle volatility third — size up if trend (price vs EMA50) intact."""

    name = "MidVolCautiousStrategy"

    def generate_signal(
        self,
        symbol: str,
        bars: pd.DataFrame,
        regime_state: RegimeState,
        *,
        regime_name: str,
    ) -> Optional[Signal]:
        ind = self.cfg.indicators
        bs = self.cfg.bucket_stops
        alloc = self.cfg.allocation
        if not _require_ohlcv(bars, ind.min_ohlcv_bars):
            return None
        allowed, dip_info = passes_dip_gate(bars, regime_name, self.cfg)
        if not allowed:
            return None
        h, low, c = _col(bars, "high"), _col(bars, "low"), _col(bars, "close")
        atr = _atr(h, low, c, ind.atr_window).iloc[-1]
        ema_line = float(_ema(c, ind.ema_window).iloc[-1])
        px = float(c.iloc[-1])
        trend_ok = px > ema_line
        if trend_ok:
            alloc_pct = min(float(alloc.mid_vol_allocation_trend), 1.0)
            reason_extra = f"trend intact (px>EMA{ind.ema_window})"
        else:
            alloc_pct = min(float(alloc.mid_vol_allocation_no_trend), 1.0)
            reason_extra = f"trend weak (px<=EMA{ind.ema_window})"
        lev = 1.0
        stop = float(ema_line - float(bs.mid_vol_stop_ema_atr_mult) * atr)
        conf = self._base_confidence(regime_state)
        tp = compute_take_profit(px, stop, float(atr), "mid_vol", Direction.LONG)
        reason = (
            f"{self.name}: mid-vol — {reason_extra}; alloc={alloc_pct:.0%}; "
            f"stop=EMA{ind.ema_window}-{bs.mid_vol_stop_ema_atr_mult:g}ATR={stop:.4f}"
            + (f"; tp={tp:.4f}" if tp is not None else "; tp=off")
        )
        ts = bars.index[-1]
        ts_dt = ts.to_pydatetime() if hasattr(ts, "to_pydatetime") else datetime.now(timezone.utc)
        if hasattr(ts_dt, "tzinfo") and ts_dt.tzinfo is None:
            ts_dt = ts_dt.replace(tzinfo=timezone.utc)
        return Signal(
            symbol=symbol,
            direction=Direction.LONG,
            confidence=conf,
            entry_price=px,
            stop_loss=stop,
            take_profit=tp,
            position_size_pct=alloc_pct,
            leverage=lev,
            regime_id=int(regime_state.state_id),
            regime_name=regime_name,
            regime_probability=conf,
            timestamp=ts_dt if isinstance(ts_dt, datetime) else datetime.now(timezone.utc),
            reasoning=reason,
            strategy_name=self.name,
            metadata={
                "bucket": "mid_vol",
                "trend_ok": trend_ok,
                "entry_mode": self.cfg.entry_mode.mode,
                **dip_info,
            },
        )


class HighVolDefensiveStrategy(BaseStrategy):
    """Highest volatility third — reduced allocation, wider stop, stay long for rebounds."""

    name = "HighVolDefensiveStrategy"

    def generate_signal(
        self,
        symbol: str,
        bars: pd.DataFrame,
        regime_state: RegimeState,
        *,
        regime_name: str,
    ) -> Optional[Signal]:
        ind = self.cfg.indicators
        bs = self.cfg.bucket_stops
        alloc = self.cfg.allocation
        if not _require_ohlcv(bars, ind.min_ohlcv_bars):
            return None
        h, low, c = _col(bars, "high"), _col(bars, "low"), _col(bars, "close")
        atr = _atr(h, low, c, ind.atr_window).iloc[-1]
        ema_line = float(_ema(c, ind.ema_window).iloc[-1])
        px = float(c.iloc[-1])
        alloc_pct = min(float(alloc.high_vol_allocation), 1.0)
        lev = 1.0
        stop = float(ema_line - float(bs.high_vol_stop_ema_atr_mult) * atr)
        conf = self._base_confidence(regime_state)
        tp = compute_take_profit(px, stop, float(atr), "high_vol", Direction.LONG)
        reason = (
            f"{self.name}: high-vol — alloc={alloc_pct:.0%}; "
            f"stop=EMA{ind.ema_window}-{bs.high_vol_stop_ema_atr_mult:g}ATR={stop:.4f}"
            + (f"; tp={tp:.4f}" if tp is not None else "; tp=off")
        )
        ts = bars.index[-1]
        ts_dt = ts.to_pydatetime() if hasattr(ts, "to_pydatetime") else datetime.now(timezone.utc)
        if hasattr(ts_dt, "tzinfo") and ts_dt.tzinfo is None:
            ts_dt = ts_dt.replace(tzinfo=timezone.utc)
        return Signal(
            symbol=symbol,
            direction=Direction.LONG,
            confidence=conf,
            entry_price=px,
            stop_loss=stop,
            take_profit=tp,
            position_size_pct=alloc_pct,
            leverage=lev,
            regime_id=int(regime_state.state_id),
            regime_name=regime_name,
            regime_probability=conf,
            timestamp=ts_dt if isinstance(ts_dt, datetime) else datetime.now(timezone.utc),
            reasoning=reason,
            strategy_name=self.name,
            metadata={"bucket": "high_vol"},
        )


# --- Backward-compatible aliases (legacy naming) --------------------------------
CrashDefensiveStrategy = HighVolDefensiveStrategy
BearTrendStrategy = HighVolDefensiveStrategy
BearMarketStrategy = HighVolDefensiveStrategy
PanicStrategy = HighVolDefensiveStrategy

MeanReversionStrategy = MidVolCautiousStrategy
NeutralDriftStrategy = MidVolCautiousStrategy
ConsolidationStrategy = MidVolCautiousStrategy

BullTrendStrategy = LowVolBullStrategy
EuphoriaCautiousStrategy = LowVolBullStrategy
CalmCompoundStrategy = LowVolBullStrategy
LowVolCompoundStrategy = LowVolBullStrategy


# Heuristic label→class map when code keys off HMM **names**. Orchestrator uses vol rank, not this table.
# TODO: optional future label→bucket dict for full configurability (currently class-valued legacy map).
LABEL_TO_STRATEGY: Dict[str, Type[BaseStrategy]] = {
    "CRASH": HighVolDefensiveStrategy,
    "STRONG_BEAR": HighVolDefensiveStrategy,
    "BEAR": MidVolCautiousStrategy,
    "WEAK_BEAR": MidVolCautiousStrategy,
    "NEUTRAL": MidVolCautiousStrategy,
    "WEAK_BULL": LowVolBullStrategy,
    "STRONG_BULL": LowVolBullStrategy,
    "BULL": LowVolBullStrategy,
    "EUPHORIA": LowVolBullStrategy,
}
for _tup in REGIME_LABELS_BY_COUNT.values():
    for _lab in _tup:
        LABEL_TO_STRATEGY.setdefault(_lab, MidVolCautiousStrategy)


class StrategyOrchestrator:
    """Maps semantic ``regime_id`` → strategy by **volatility rank** (ignores return-sorted labels)."""

    def __init__(
        self,
        regime_infos: List[RegimeInfo],
        strategy_cfg: Optional[Any] = None,
        hmm_cfg: Optional[Any] = None,
        *,
        config_module: Optional[Any] = None,
    ) -> None:
        """Optionally pass ``config_module`` (e.g. the :mod:`config` module) to load ``STRATEGY`` / ``HMM``."""
        if config_module is not None:
            if strategy_cfg is None and hasattr(config_module, "STRATEGY"):
                strategy_cfg = config_module.STRATEGY
            if hmm_cfg is None and hasattr(config_module, "HMM"):
                hmm_cfg = config_module.HMM
        self.strategy_cfg = strategy_cfg if strategy_cfg is not None else STRATEGY_CFG
        self.hmm_cfg = hmm_cfg if hmm_cfg is not None else HMM_CFG
        rr = self.strategy_cfg.regime_routing
        self._defensive_labels = frozenset(x.upper() for x in rr.defensive_label_set)
        self._crash_labels = frozenset(x.upper() for x in rr.crash_label_set)
        self._regime_infos: List[RegimeInfo] = list(regime_infos)
        self._low = LowVolBullStrategy(self.strategy_cfg)
        self._mid = MidVolCautiousStrategy(self.strategy_cfg)
        self._high = HighVolDefensiveStrategy(self.strategy_cfg)
        self._regime_id_to_strategy: Dict[int, BaseStrategy] = {}
        self._vol_rank_by_regime_id: Dict[int, int] = {}
        self._stop_out_cooldown: Dict[str, datetime] = {}
        self._cooldown_bars: int = int(
            getattr(self.strategy_cfg.regime_routing, "reentry_cooldown_bars", 288)
        )  # bars before re-entry allowed after a stop
        self._rebuild_mapping()

    def record_stop_out(self, symbol: str, *, bar_time: Optional[datetime] = None) -> None:
        """Remember a stop-out on ``symbol`` for :meth:`generate_signals` re-entry cooldown."""
        t = bar_time if bar_time is not None else datetime.now(timezone.utc)
        if t.tzinfo is None:
            t = t.replace(tzinfo=timezone.utc)
        else:
            t = t.astimezone(timezone.utc)
        self._stop_out_cooldown[str(symbol)] = t

    @staticmethod
    def _bars_after_stop_timestamp(df: pd.DataFrame, stop_bar_end: datetime) -> int:
        """Count bars in ``df`` whose timestamp is strictly after ``stop_bar_end``.

        ``stop_bar_end`` is the label of the bar where the stop fired (same as
        ``record_stop_out(..., bar_time=...)``). Re-entry is blocked while this
        count is ``< cooldown_bars`` (full bars *after* the stop bar only).
        """
        if df is None or len(df) == 0:
            return 0
        stop_ts = pd.Timestamp(stop_bar_end)
        if stop_ts.tz is None:
            stop_ts = stop_ts.tz_localize("UTC")
        else:
            stop_ts = stop_ts.tz_convert("UTC")
        idx = pd.to_datetime(df.index, utc=True)
        pos = int(idx.searchsorted(stop_ts, side="right"))
        return int(len(idx) - pos)

    def update_regime_infos(self, regime_infos: List[RegimeInfo]) -> None:
        """Call after HMM retrain so vol ranks and strategy mapping stay aligned."""
        self._regime_infos = list(regime_infos)
        self._rebuild_mapping()

    def _rebuild_mapping(self) -> None:
        self._regime_id_to_strategy.clear()
        self._vol_rank_by_regime_id.clear()
        if not self._regime_infos:
            logger.warning("StrategyOrchestrator: empty regime_infos")
            return
        rr = self.strategy_cfg.regime_routing
        low_max = float(rr.low_vol_rank_max)
        high_min = float(rr.high_vol_rank_min)
        sorted_by_vol = sorted(self._regime_infos, key=lambda r: r.expected_volatility)
        n = len(sorted_by_vol)
        for vol_rank, info in enumerate(sorted_by_vol):
            self._vol_rank_by_regime_id[int(info.regime_id)] = vol_rank
            pos = float(vol_rank) / float(max(n - 1, 1)) if n > 1 else 0.5
            if pos <= low_max:
                self._regime_id_to_strategy[int(info.regime_id)] = self._low
            elif pos >= high_min:
                self._regime_id_to_strategy[int(info.regime_id)] = self._high
            else:
                self._regime_id_to_strategy[int(info.regime_id)] = self._mid

    def strategy_for_regime(self, regime_id: int) -> Optional[BaseStrategy]:
        return self._regime_id_to_strategy.get(int(regime_id))

    def strategy_for_state(self, regime_state: RegimeState) -> Optional[BaseStrategy]:
        """Resolve strategy by semantic label first (defensive_label_set), falling back to vol-rank mapping."""
        label = (regime_state.label or "").upper()
        if label in self._defensive_labels:
            return self._high
        return self.strategy_for_regime(regime_state.state_id)

    def vol_position_score(self, regime_id: int) -> float:
        """0 = lowest vol regime, 1 = highest vol regime (by ``expected_volatility`` sort)."""
        n = len(self._regime_infos)
        if n <= 1:
            return 0.5
        r = self._vol_rank_by_regime_id.get(int(regime_id))
        if r is None:
            return 0.5
        return float(r) / float(max(n - 1, 1))

    def generate_signals(
        self,
        symbols: List[str],
        bars: Mapping[str, pd.DataFrame],
        regime_state: RegimeState,
        is_flickering: bool = False,
        *,
        current_allocations_pct: Optional[Mapping[str, float]] = None,
    ) -> List[Signal]:
        """Produce one signal per symbol; applies confidence/flicker uncertainty overlay."""
        out: List[Signal] = []
        regime_name = regime_state.label
        strat = self.strategy_for_state(regime_state)
        if strat is None:
            logger.warning("No strategy mapping for regime_id=%s", regime_state.state_id)
            return out

        label = (regime_state.label or "").upper()
        is_crash_label = label in self._crash_labels

        uncertain = (
            is_flickering
            or regime_state.flickering
            or self._base_confidence(regime_state) < float(self.hmm_cfg.min_confidence)
        )

        for sym in symbols:
            df = bars.get(sym)
            if df is None:
                continue
            sig = strat.generate_signal(sym, df, regime_state, regime_name=regime_name)
            if sig is None:
                continue

            # EUPHORIA trend-confirmation gate using DAILY EMA200 to reduce intraday whipsaw.
            if (regime_name or "").upper() == "EUPHORIA":
                c_intraday = _col(df, "close")
                # Resample to daily closes (UTC) for trend filter
                try:
                    daily_close = c_intraday.resample("1D").last().dropna()
                except Exception:
                    daily_close = c_intraday
                if len(daily_close) >= 200:
                    ema200 = _ema(daily_close, 200)
                    ema50 = _ema(daily_close, 50)
                    ema200_now = float(ema200.iloc[-1])
                    ema50_now = float(ema50.iloc[-1])
                    px_now = float(daily_close.iloc[-1])
                    trend_confirmed = (px_now > ema200_now) and (ema50_now > ema200_now)
                    if not trend_confirmed:
                        sig.position_size_pct = 0.0
                        sig.metadata = dict(sig.metadata)
                        sig.metadata["euphoria_trend_gate"] = "blocked_daily_ema"
                        sig.reasoning = f"{sig.reasoning} | EUPHORIA daily-EMA200 gate blocked"

            shock = detect_shock(df, self.strategy_cfg)
            sig = self._apply_defensive_overlays(sig, regime_state, shock, is_crash_label)
            sig = self._apply_uncertainty(sig, uncertain, regime_state)
            sig = self._apply_regime_allocation_cap(sig, regime_state)
            sig = self._apply_rebalance_gate(sym, sig, current_allocations_pct)

            # Re-entry cooldown: no new allocation until enough bars after a stop-out.
            last_stop = self._stop_out_cooldown.get(str(sym))
            if last_stop is not None and float(sig.position_size_pct) > 0.0:
                bars_since = self._bars_after_stop_timestamp(df, last_stop)
                if bars_since < self._cooldown_bars:
                    sig.position_size_pct = 0.0
                    sig.metadata = dict(sig.metadata)
                    sig.metadata["reentry_cooldown"] = True
                    sig.metadata["reentry_cooldown_bars"] = bars_since
                    sig.reasoning = f"{sig.reasoning} | re-entry cooldown active"

            out.append(sig)
        return out

    def _base_confidence(self, regime_state: RegimeState) -> float:
        sid = int(regime_state.state_id)
        if 0 <= sid < len(regime_state.state_probabilities):
            return float(regime_state.state_probabilities[sid])
        return float(regime_state.probability)

    def _apply_defensive_overlays(
        self,
        sig: Signal,
        regime_state: RegimeState,
        shock: Dict[str, Any],
        is_crash_label: bool,
    ) -> Signal:
        """Cap exposure and force lev=1 on shock or crash_label_set labels.

        Runs *before* uncertainty halving so the cap composes with that downstream.
        """
        sig.metadata = dict(sig.metadata)
        sig.metadata["shock"] = dict(shock)

        if is_crash_label:
            crash_cap = float(self.strategy_cfg.allocation.crash_allocation)
            if float(sig.position_size_pct) > crash_cap:
                sig.position_size_pct = crash_cap
            sig.leverage = 1.0
            sig.metadata["crash_label_cap_applied"] = True
            sig.reasoning = f"{sig.reasoning} | crash-label cap={crash_cap:.0%}"

        if shock.get("triggered"):
            cap = float(self.strategy_cfg.shock.shock_defensive_cap)
            if float(sig.position_size_pct) > cap:
                sig.position_size_pct = cap
            sig.leverage = 1.0
            sig.metadata["shock_cap_applied"] = True
            if _SHOCK_NOTE not in sig.reasoning:
                sig.reasoning = f"{sig.reasoning} {_SHOCK_NOTE} cap={cap:.0%}"
        return sig

    def _apply_uncertainty(self, sig: Signal, uncertain: bool, regime_state: RegimeState) -> Signal:
        """Apply HMM path sizing (transition/flicker), then orchestrator uncertainty halve + lev 1.0."""
        u_mult = float(regime_state.uncertainty_size_multiplier)
        reason = sig.reasoning
        pos_pct = float(sig.position_size_pct) * u_mult
        lev = float(sig.leverage)

        if uncertain:
            pos_pct *= float(self.strategy_cfg.orchestrator_uncertainty.uncertainty_size_mult)
            lev = 1.0
            if _UNCERTAINTY_NOTE not in reason:
                reason = f"{reason} {_UNCERTAINTY_NOTE}"

        sig.position_size_pct = float(min(max(pos_pct, 0.0), 1.0))
        sig.leverage = lev
        sig.reasoning = reason
        sig.metadata = dict(sig.metadata)
        sig.metadata["uncertainty_mode"] = uncertain
        sig.metadata["hmm_uncertainty_mult"] = u_mult
        return sig

    def _apply_regime_allocation_cap(
        self,
        sig: Signal,
        regime_state: RegimeState,
    ) -> Signal:
        """Clamp ``position_size_pct`` to the per-regime cap (config-driven, asset-aware).

        Runs after defensive overlays and uncertainty, before the rebalance gate, so
        the cap is the final ceiling on target allocation that live and backtest paths
        consume. Never raises allocation; preserves explicit zero/exit.
        """
        cap_cfg = getattr(self.strategy_cfg, "regime_allocation_cap", None)
        if cap_cfg is None:
            return sig
        capped, cap_applied = apply_regime_allocation_cap(
            sig.position_size_pct, regime_state.label, cap_cfg
        )
        if cap_applied is not None:
            sig.position_size_pct = float(capped)
            sig.metadata = dict(sig.metadata)
            sig.metadata["regime_allocation_cap_applied"] = float(cap_applied)
            sig.reasoning = (
                f"{sig.reasoning} | regime cap[{(regime_state.label or '').upper()}]={cap_applied:.0%}"
            )
        return sig

    def _apply_rebalance_gate(
        self,
        symbol: str,
        sig: Signal,
        current_allocations_pct: Optional[Mapping[str, float]],
    ) -> Signal:
        """If current allocation within rebalance band of target, flatten (no trade)."""
        if current_allocations_pct is None:
            return sig
        cur = current_allocations_pct.get(symbol)
        if cur is None:
            return sig
        target = float(sig.position_size_pct)
        cur_eff = float(cur)
        thr = self.strategy_cfg.rebalance.rebalance_threshold
        if not allocation_delta_exceeds_rebalance(cur_eff, target, thr):
            sig.direction = Direction.FLAT
            sig.metadata = dict(sig.metadata)
            sig.metadata["rebalance_skipped"] = True
            sig.reasoning = (
                f"{sig.reasoning} | rebalance skipped (|target-current|≤{thr:.0%})"
            )
        return sig


__all__ = [
    "Direction",
    "Signal",
    "BaseStrategy",
    "LowVolBullStrategy",
    "MidVolCautiousStrategy",
    "HighVolDefensiveStrategy",
    "StrategyOrchestrator",
    "allocation_delta_exceeds_rebalance",
    "apply_regime_allocation_cap",
    "compute_take_profit",
    "detect_shock",
    "passes_dip_gate",
    "DEFENSIVE_LABELS",
    "CRASH_LABELS",
    "LABEL_TO_STRATEGY",
    "CrashDefensiveStrategy",
    "BearTrendStrategy",
    "MeanReversionStrategy",
    "BullTrendStrategy",
    "EuphoriaCautiousStrategy",
]
