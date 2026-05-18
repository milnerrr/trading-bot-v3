"""Walk-forward intraday backtest using IntradayOrchestrator + DiscreteBacktestEngine."""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

import config
from backtest.discrete_engine import DiscreteBacktestEngine
from core.intraday_orchestrator import IntradayOrchestrator
from core.intraday_strategies.indicators import resample_ohlcv
from core.regime_strategies import Direction
from data.feature_engineering import build_hmm_feature_matrix, dropna_features_and_return
from hmm_engine import VolatilityHmmEngine

logger = logging.getLogger(__name__)


def _safe_state(regime_id: int, confidence: float, probs: np.ndarray, regime_name: str = "UNKNOWN"):
    from hmm_engine import RegimeState

    return RegimeState(
        label=str(regime_name),
        state_id=int(regime_id),
        probability=float(confidence),
        state_probabilities=probs.copy(),
        is_confirmed=True,
    )


def run_intraday_discrete_walk_forward(
    *,
    symbol: str,
    intraday_bars: pd.DataFrame,
    daily_bars: pd.DataFrame,
    train_window: int,
    test_window: int,
    step_size: int,
    initial_capital: float,
    commission_pct: float,
    slippage_pct: float,
    fill_delay_bars: int,
    strategy_mode: str = "orchestrated",
    fast_regime_only: bool = False,
    signal_eval_interval_minutes: int = 5,
    intraday_bar_minutes: int = 5,
    replay_start: Optional[pd.Timestamp] = None,
    random_seed: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    """Causal intraday discrete simulation with daily HMM regime (strictly prior daily bar)."""
    from datetime import timezone

    full_features_raw, full_logret_raw = build_hmm_feature_matrix(
        daily_bars, zscore_window=config.HMM.feature_zscore_window
    )
    full_features, full_logret = dropna_features_and_return(full_features_raw, full_logret_raw)
    valid_idx = full_features.index
    warmup_needed = int(train_window + test_window)
    if full_features.empty or len(valid_idx) < warmup_needed:
        raise ValueError(
            "Daily HMM warmup is too short for the requested IS/OOS windows. "
            f"replay_start={pd.Timestamp(replay_start).isoformat() if replay_start is not None else 'unset'}, "
            f"warmup_needed={warmup_needed}, "
            f"available_daily_feature_bars={len(valid_idx)}, "
            f"daily_input_rows={len(daily_bars)}."
        )

    idx = pd.DatetimeIndex(intraday_bars.index)
    if idx.tz is None:
        intraday_bars = intraday_bars.copy()
        intraday_bars.index = idx.tz_localize(timezone.utc)
    else:
        intraday_bars = intraday_bars.tz_convert(timezone.utc)

    engine = DiscreteBacktestEngine(
        initial_capital=initial_capital,
        commission_pct=commission_pct,
        slippage_pct=slippage_pct,
        fill_delay_bars=fill_delay_bars,
        cooldown_bars_after_stop=int(config.INTRADAY.cooldown_bars_after_stop),
        symbol=symbol,
    )
    orchestrator = IntradayOrchestrator(
        use_hmm_overlay=not fast_regime_only,
        strategy_filter=strategy_mode,
    )

    regimes: List[Dict[str, Any]] = []
    fast_regime_series: List[Dict[str, Any]] = []
    eval_every = max(1, int(signal_eval_interval_minutes) // max(1, int(intraday_bar_minutes)))

    daily_norm = full_features.index.normalize()
    daily_arr = full_features.to_numpy(dtype=float)

    window_start = 0
    min_oos = max(1, int(test_window) // 4)

    while window_start + train_window + test_window <= len(valid_idx):
        is_start = window_start
        is_end = window_start + train_window
        oos_end = min(is_end + test_window, len(valid_idx))
        if oos_end - is_end < min_oos:
            break

        is_index = valid_idx[is_start:is_end]
        is_features = full_features.loc[is_index]
        is_logret = full_logret.loc[is_index]
        hmm = VolatilityHmmEngine()
        ovr = min(int(config.HMM.min_model_train_bars), len(is_features))
        hmm.fit(
            is_features.to_numpy(dtype=float),
            is_logret.to_numpy(dtype=float),
            min_train_bars_override=ovr,
        )
        regime_name_by_id = {r.regime_id: r.regime_name for r in hmm._regime_infos}

        oos_start_ts = valid_idx[is_end]
        oos_end_ts = valid_idx[oos_end - 1]
        day_start = pd.Timestamp(oos_start_ts).tz_convert(timezone.utc).normalize()
        day_end = pd.Timestamp(oos_end_ts).tz_convert(timezone.utc).normalize() + pd.Timedelta(days=1)

        if replay_start is not None:
            rs_ts = pd.Timestamp(replay_start)
            if rs_ts.tz is None:
                rs_ts = rs_ts.tz_localize(timezone.utc)
            else:
                rs_ts = rs_ts.tz_convert(timezone.utc)
            if day_end <= rs_ts.normalize():
                window_start += step_size
                continue

        mask = (intraday_bars.index >= day_start) & (intraday_bars.index < day_end)
        window_intraday = intraday_bars.loc[mask]
        if window_intraday.empty:
            window_start += step_size
            continue

        try:
            base_pos = int(intraday_bars.index.get_loc(window_intraday.index[0]))
        except KeyError:
            base_pos = int(intraday_bars.index.searchsorted(window_intraday.index[0]))

        window_idx = window_intraday.index
        day_regime_cache: Dict[pd.Timestamp, Dict[str, Any]] = {}

        for i in range(len(window_idx)):
            ts = window_idx[i]
            global_pos = base_pos + i
            bar_slice = intraday_bars.iloc[: global_pos + 1]
            if len(bar_slice) < 30:
                continue

            ts_norm = pd.Timestamp(ts).tz_convert(timezone.utc).normalize()
            if ts_norm not in day_regime_cache:
                prior_mask = daily_norm < ts_norm
                if not prior_mask.any():
                    day_regime_cache[ts_norm] = {
                        "regime_id": -1,
                        "regime_name": "UNKNOWN",
                        "confidence": 0.0,
                        "probs": np.array([1.0]),
                    }
                else:
                    last_i = int(np.where(prior_mask)[0][-1])
                    oos_clean = daily_arr[: last_i + 1]
                    probs = hmm.predict_regime_proba(oos_clean)[-1]
                    regime_id = int(np.argmax(probs))
                    confidence = float(probs[regime_id])
                    regime_name = regime_name_by_id.get(regime_id, f"REGIME_{regime_id}")
                    day_regime_cache[ts_norm] = {
                        "regime_id": regime_id,
                        "regime_name": regime_name,
                        "confidence": confidence,
                        "probs": probs,
                    }

            dr = day_regime_cache[ts_norm]
            rs = _safe_state(
                dr["regime_id"],
                dr["confidence"],
                dr["probs"],
                regime_name=dr["regime_name"],
            )

            row = window_intraday.iloc[i]
            open_px = float(row["open"])
            high_px = float(row["high"])
            low_px = float(row["low"])
            close_px = float(row["close"])

            fr_state = orchestrator.fast.update(resample_ohlcv(bar_slice, "5min"))
            fast_regime_series.append({"timestamp": ts, "fast_regime": fr_state.active.value})

            if i % eval_every == 0:
                signals = orchestrator.generate_signals(
                    symbol,
                    bar_slice,
                    regime_state=rs,
                    bar_index=i,
                    bar_timestamp=ts,
                    portfolio_equity=engine._equity(close_px),
                )
                for sig in signals:
                    if sig.direction == Direction.LONG:
                        engine.apply_signal(sig, bar_index=i, bar_time=ts)

            engine.update_open_positions(
                bar_index=i,
                bar_time=ts,
                open_px=open_px,
                high_px=high_px,
                low_px=low_px,
                close_px=close_px,
            )

            regimes.append(
                {
                    "timestamp": ts,
                    "symbol": symbol,
                    "regime_id": dr["regime_id"],
                    "regime_name": dr["regime_name"],
                    "confidence": dr["confidence"],
                    "fast_regime": fr_state.active.value,
                    "target_allocation": 0.0,
                }
            )

        window_start += step_size

    eq_df = engine.equity_dataframe()
    if eq_df.empty:
        raise ValueError("No equity rows from discrete intraday backtest.")
    trades_df = engine.trades_dataframe()
    regime_df = pd.DataFrame(regimes).drop_duplicates("timestamp", keep="last") if regimes else pd.DataFrame()
    meta = {
        "engine": "discrete",
        "strategy_mode": strategy_mode,
        "fast_regime_only": fast_regime_only,
        "rejected_signals": len(engine.rejected_signals),
        "fast_regime_rows": len(fast_regime_series),
    }
    return eq_df, trades_df, regime_df, meta
