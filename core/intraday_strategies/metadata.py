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
