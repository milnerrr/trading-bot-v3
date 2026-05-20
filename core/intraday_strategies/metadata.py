"""Required ``Signal.metadata`` keys for intraday strategies."""

from __future__ import annotations

from typing import Any, Dict, Optional

REQUIRED_METADATA_KEYS = frozenset(
    {
        "intraday_strategy_id",
        "fast_regime",
        "hmm_state",
        "timeframe",
        "expected_edge_pct",
        "estimated_round_trip_fee_pct",
        "cooldown_bars_after_stop",
    }
)


def build_intraday_metadata(
    *,
    intraday_strategy_id: str,
    fast_regime: str,
    hmm_state: str = "unknown",
    timeframe: str = "5m",
    expected_edge_pct: float = 0.0,
    estimated_round_trip_fee_pct: float = 0.005,
    cooldown_bars_after_stop: int = 0,
    **extra: Any,
) -> Dict[str, Any]:
    meta: Dict[str, Any] = {
        "intraday_strategy_id": intraday_strategy_id,
        "fast_regime": fast_regime,
        "hmm_state": hmm_state,
        "timeframe": timeframe,
        "expected_edge_pct": float(expected_edge_pct),
        "estimated_round_trip_fee_pct": float(estimated_round_trip_fee_pct),
        "cooldown_bars_after_stop": int(cooldown_bars_after_stop),
    }
    meta.update(extra)
    return meta


def merge_intraday_metadata(
    base: Optional[Dict[str, Any]],
    *,
    intraday_strategy_id: str,
    fast_regime: str,
    hmm_state: str = "unknown",
    timeframe: str = "5m",
    expected_edge_pct: float = 0.0,
    estimated_round_trip_fee_pct: float = 0.005,
    cooldown_bars_after_stop: int = 0,
    **extra: Any,
) -> Dict[str, Any]:
    out = dict(base or {})
    out.update(
        build_intraday_metadata(
            intraday_strategy_id=intraday_strategy_id,
            fast_regime=fast_regime,
            hmm_state=hmm_state,
            timeframe=timeframe,
            expected_edge_pct=expected_edge_pct,
            estimated_round_trip_fee_pct=estimated_round_trip_fee_pct,
            cooldown_bars_after_stop=cooldown_bars_after_stop,
            **extra,
        )
    )
    return out


def metadata_complete(meta: Dict[str, Any]) -> bool:
    return REQUIRED_METADATA_KEYS.issubset(set(meta.keys()))


def has_minimum_expected_edge(
    expected_edge_pct: float,
    round_trip_fee_pct: float,
    min_edge_multiple: float,
) -> bool:
    """True when advisory expected edge clears the fee gate (no fixed TP required)."""
    try:
        edge = float(expected_edge_pct)
        fee_rt = float(round_trip_fee_pct)
        mult = float(min_edge_multiple)
    except (TypeError, ValueError):
        return False
    return edge >= fee_rt * mult


def has_minimum_reward_after_fees(
    entry_price: float,
    take_profit: Optional[float],
    round_trip_fee_pct: float,
    min_edge_multiple: float,
) -> bool:
    """True when TP distance clears round-trip fee gate."""
    try:
        entry = float(entry_price)
        tp = float(take_profit) if take_profit is not None else None
        fee_rt = float(round_trip_fee_pct)
        mult = float(min_edge_multiple)
    except (TypeError, ValueError):
        return False
    if entry <= 0.0 or tp is None:
        return False
    gross_edge_pct = abs(tp - entry) / entry
    return gross_edge_pct >= fee_rt * mult
