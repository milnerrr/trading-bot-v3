"""Walk-forward intraday backtest using IntradayOrchestrator + DiscreteBacktestEngine."""

from __future__ import annotations

import json
import logging
import time as _time_module
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

import config
from backtest.discrete_engine import DiscreteBacktestEngine
from backtest.strategy_diagnostics import StrategyDiagnostics
from core.intraday_orchestrator import IntradayOrchestrator
from core.regime_strategies import Direction
from data.feature_engineering import build_hmm_feature_matrix, dropna_features_and_return
from hmm_engine import VolatilityHmmEngine
from risk_manager import (
    REQUIRED_RISK_REJECTION_CODES,
    RISK_REJECT_UNKNOWN,
    PortfolioState,
    PositionState,
    RiskManager,
)

logger = logging.getLogger(__name__)

# Match live ``TradingSystem`` bar_history retention (main.py tail(5000)).
_INTRADAY_BAR_LOOKBACK = 5000

# #region agent log
_DEBUG_LOG_PATH = "/Users/milnerr/Projects/trading-bot-v3/.cursor/debug-936aa7.log"


def _agent_dbg(hypothesis_id: str, location: str, message: str, data: dict, *, run_id: str = "pre-fix") -> None:
    payload = {
        "sessionId": "936aa7",
        "runId": run_id,
        "hypothesisId": hypothesis_id,
        "location": location,
        "message": message,
        "data": data,
        "timestamp": int(_time_module.time() * 1000),
    }
    try:
        with open(_DEBUG_LOG_PATH, "a", encoding="utf-8") as _f:
            _f.write(json.dumps(payload, default=str) + "\n")
    except Exception:
        pass


def _agent_dbg_sample_bar(i: int) -> bool:
    return i == 0 or i in (99, 999, 4999, 9999, 19999) or (i > 0 and i % 10000 == 0)


# #endregion


def _safe_state(regime_id: int, confidence: float, probs: np.ndarray, regime_name: str = "UNKNOWN"):
    from hmm_engine import RegimeState

    return RegimeState(
        label=str(regime_name),
        state_id=int(regime_id),
        probability=float(confidence),
        state_probabilities=probs.copy(),
        is_confirmed=True,
    )


def _required_risk_rejected_counts() -> Dict[str, int]:
    return {str(code): 0 for code in REQUIRED_RISK_REJECTION_CODES}


def _aggregate_risk_rejected(rows: List[Dict[str, Any]]) -> Dict[str, int]:
    counts = _required_risk_rejected_counts()
    for row in rows:
        if str(row.get("reason")) != "risk_manager":
            continue
        code = str(row.get("risk_reject_code") or RISK_REJECT_UNKNOWN)
        if code not in counts:
            counts[code] = 0
        counts[code] = int(counts[code]) + 1
    return counts


def _build_risk_rejection_log_rows(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for row in rows:
        if str(row.get("reason")) != "risk_manager":
            continue
        out.append(
            {
                "timestamp": row.get("timestamp"),
                "symbol": row.get("symbol"),
                "strategy_id": row.get("strategy_id"),
                "fast_regime": row.get("fast_regime"),
                "hmm_state": row.get("hmm_state"),
                "rejection_code": row.get("risk_reject_code") or RISK_REJECT_UNKNOWN,
                "rejection_reason": row.get("risk_reject_reason"),
                "entry_price": row.get("entry_price"),
                "stop_loss": row.get("stop_loss"),
                "take_profit": row.get("take_profit"),
                "position_size_pct": row.get("position_size_pct"),
                "confidence": row.get("confidence"),
                "expected_edge_pct": row.get("expected_edge_pct"),
                "estimated_round_trip_fee_pct": row.get("estimated_round_trip_fee_pct"),
                "fee_edge_threshold_pct": row.get("fee_edge_threshold_pct"),
                "take_profit_edge_pct": row.get("take_profit_edge_pct"),
                "portfolio_equity": row.get("portfolio_equity"),
                "available_cash": row.get("available_cash"),
                "open_positions": row.get("open_positions"),
                "proposed_notional": row.get("proposed_notional"),
                "raw_qty": row.get("raw_qty"),
                "rounded_qty": row.get("rounded_qty"),
                "min_qty": row.get("min_qty"),
                "crypto_min_notional_usd": row.get("crypto_min_notional_usd"),
                "min_trade_increment": row.get("min_trade_increment"),
            }
        )
    return out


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
        strategy_cooldown_bars={
            "vwap_mr": int(getattr(config.INTRADAY.vwap_mr, "cooldown_bars_after_stop", 12)),
            "ema_momentum": int(getattr(config.INTRADAY.ema_momentum, "cooldown_bars_after_stop", 6)),
            "bb_keltner_squeeze": int(
                getattr(config.INTRADAY.bb_keltner_squeeze, "cooldown_bars_after_stop", 12)
            ),
            "donchian_breakout": int(getattr(config.INTRADAY.donchian_breakout, "cooldown_bars_after_stop", 12)),
        },
        min_expected_edge_vs_fees=float(getattr(config.RISK, "min_expected_edge_vs_fees", 1.5)),
        same_bar_exit_policy=str(getattr(config.INTRADAY, "same_bar_exit_policy", "conservative")),
        symbol=symbol,
    )
    risk_manager = RiskManager()
    orchestrator = IntradayOrchestrator(
        use_hmm_overlay=not fast_regime_only,
        strategy_filter=strategy_mode,
        enabled_strategies=getattr(config.INTRADAY, "enabled_strategies", ("ema_momentum", "vwap_mr")),
        strategy_diagnostics=StrategyDiagnostics(),
    )
    strategy_diagnostics = orchestrator.strategy_diagnostics
    risk_approved_counts: Dict[str, int] = {}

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
        # #region agent log
        _fold_t0 = _time_module.time()
        _agent_dbg(
            "H4",
            "intraday_discrete_runner.py:fold_start",
            "walk_forward_fold",
            {
                "window_start": int(window_start),
                "base_pos": int(base_pos),
                "window_intraday_bars": int(len(window_idx)),
                "total_intraday_bars": int(len(intraday_bars)),
            },
        )
        # #endregion

        for i in range(len(window_idx)):
            ts = window_idx[i]
            global_pos = base_pos + i
            end_pos = int(global_pos) + 1
            start_pos = max(0, end_pos - _INTRADAY_BAR_LOOKBACK)
            bar_slice = intraday_bars.iloc[start_pos:end_pos]
            # #region agent log
            if _agent_dbg_sample_bar(i):
                _agent_dbg(
                    "H1",
                    "intraday_discrete_runner.py:bar_loop",
                    "bar_slice_growth",
                    {
                        "i": int(i),
                        "global_pos": int(global_pos),
                        "bar_slice_start_pos": int(start_pos),
                        "bar_slice_len": int(len(bar_slice)),
                        "fold_elapsed_s": round(_time_module.time() - _fold_t0, 3),
                    },
                    run_id="post-fix",
                )
            # #endregion
            if len(bar_slice) < 30:
                continue

            ts_norm = pd.Timestamp(ts).tz_convert(timezone.utc).normalize()
            if ts_norm not in day_regime_cache:
                prior_n = int(daily_norm.searchsorted(ts_norm, side="left"))
                if prior_n < 1:
                    day_regime_cache[ts_norm] = {
                        "regime_id": -1,
                        "regime_name": "UNKNOWN",
                        "confidence": 0.0,
                        "probs": np.array([1.0]),
                    }
                else:
                    oos_clean = daily_arr[:prior_n]
                    # #region agent log
                    if _agent_dbg_sample_bar(i):
                        _agent_dbg(
                            "H3",
                            "intraday_discrete_runner.py:regime_cache_miss",
                            "hmm_predict_input_size",
                            {"daily_features_len": int(len(oos_clean)), "ts_norm": str(ts_norm)},
                        )
                    # #endregion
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

            if i % eval_every == 0:
                # #region agent log
                if _agent_dbg_sample_bar(i):
                    _t_sig = _time_module.time()
                # #endregion
                signals = orchestrator.generate_signals(
                    symbol,
                    bar_slice,
                    regime_state=rs,
                    bars_5m=bar_slice,
                    bar_index=i,
                    bar_timestamp=ts,
                    portfolio_equity=engine._equity(close_px),
                )
                fr_state = orchestrator.fast.state
                # #region agent log
                if _agent_dbg_sample_bar(i):
                    _agent_dbg(
                        "H2",
                        "intraday_discrete_runner.py:generate_signals",
                        "signal_eval_duration",
                        {
                            "bar_slice_len": int(len(bar_slice)),
                            "signal_eval_s": round(_time_module.time() - _t_sig, 4),
                            "signals_n": int(len(signals)),
                        },
                        run_id="post-fix",
                    )
                # #endregion
            else:
                fr_state = orchestrator.fast.update(bar_slice)
            fast_regime_series.append({"timestamp": ts, "fast_regime": fr_state.active.value})

            if i % eval_every == 0:
                for sig in signals:
                    if sig.direction == Direction.LONG:
                        mark_px = close_px
                        positions = [
                            PositionState(
                                symbol=str(pos.signal.symbol),
                                market_value=float(pos.qty) * float(mark_px),
                            )
                            for pos in engine.positions.values()
                        ]
                        current_equity = float(engine._equity(mark_px))
                        peak_equity = max(initial_capital, current_equity)
                        if engine.equity_rows:
                            peak_equity = max(
                                peak_equity,
                                float(max(row.get("equity", initial_capital) for row in engine.equity_rows)),
                            )
                        portfolio_state = PortfolioState(
                            equity=current_equity,
                            cash=float(engine.cash),
                            buying_power=max(float(engine.cash), 0.0),
                            positions=positions,
                            peak_equity=peak_equity,
                            daily_trades_count=int(len(engine.trades)),
                            recent_signals=[],
                        )
                        decision = risk_manager.validate_signal(sig, portfolio_state)
                        if not decision.approved:
                            engine.reject_signal(
                                reason="risk_manager",
                                bar_index=i,
                                signal=sig,
                                bar_time=ts,
                                details={
                                    "risk_reject_reason": decision.rejection_reason,
                                    "risk_reject_code": decision.rejection_code or RISK_REJECT_UNKNOWN,
                                    "fast_regime": fr_state.active.value,
                                    "hmm_state": dr["regime_name"],
                                    "stop_loss": getattr(sig, "stop_loss", None),
                                    "position_size_pct": getattr(sig, "position_size_pct", None),
                                    "confidence": dr["confidence"],
                                    "take_profit_edge_pct": (
                                        abs(float(getattr(sig, "take_profit")) - float(getattr(sig, "entry_price")))
                                        / max(float(getattr(sig, "entry_price")), 1e-9)
                                        if getattr(sig, "take_profit", None) not in (None, "", 0, 0.0)
                                        and getattr(sig, "entry_price", None) not in (None, "", 0, 0.0)
                                        else None
                                    ),
                                    "portfolio_equity": current_equity,
                                    "available_cash": float(engine.cash),
                                    "open_positions": len(engine.positions),
                                    **dict(decision.rejection_details or {}),
                                },
                            )
                            continue
                        sid = str(getattr(sig, "strategy_name", "unknown"))
                        risk_approved_counts[sid] = int(risk_approved_counts.get(sid, 0)) + 1
                        engine.apply_signal(
                            decision.modified_signal or sig,
                            bar_index=i,
                            bar_time=ts,
                        )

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
    strategy_diag_snapshot = strategy_diagnostics.snapshot() if strategy_diagnostics is not None else {}
    for sid, count in risk_approved_counts.items():
        strategy_diag_snapshot.setdefault(sid, {})
        strategy_diag_snapshot[sid]["risk_approved"] = int(
            strategy_diag_snapshot[sid].get("risk_approved", 0)
        ) + int(count)
    for sid, count in engine.filled_entries_by_strategy().items():
        strategy_diag_snapshot.setdefault(sid, {})
        strategy_diag_snapshot[sid]["executed"] = int(
            strategy_diag_snapshot[sid].get("executed", 0)
        ) + int(count)
    for sid, counts in engine.rejected_counts_by_strategy_reason().items():
        strategy_diag_snapshot.setdefault(sid, {})
        if "cooldown" in counts:
            strategy_diag_snapshot[sid]["cooldown_blocked"] = int(
                strategy_diag_snapshot[sid].get("cooldown_blocked", 0)
            ) + int(counts.get("cooldown", 0))
        if "existing_position" in counts:
            strategy_diag_snapshot[sid]["existing_position_blocked"] = int(
                strategy_diag_snapshot[sid].get("existing_position_blocked", 0)
            ) + int(counts.get("existing_position", 0))
    for sid, counts in engine.trade_exit_counts_by_strategy().items():
        strategy_diag_snapshot.setdefault(sid, {})
        strategy_diag_snapshot[sid]["stopped_out"] = int(
            strategy_diag_snapshot[sid].get("stopped_out", 0)
        ) + int(counts.get("stop", 0) + counts.get("ambiguous_stop_first", 0))
        strategy_diag_snapshot[sid]["take_profit_hit"] = int(
            strategy_diag_snapshot[sid].get("take_profit_hit", 0)
        ) + int(counts.get("take_profit", 0))
        strategy_diag_snapshot[sid]["time_stop_hit"] = int(
            strategy_diag_snapshot[sid].get("time_stop_hit", 0)
        ) + int(counts.get("time_stop", 0))
        strategy_diag_snapshot[sid]["trailing_stop_hit"] = int(
            strategy_diag_snapshot[sid].get("trailing_stop_hit", 0)
        ) + int(counts.get("trailing_stop", 0))
    meta = {
        "engine": "discrete",
        "strategy_mode": strategy_mode,
        "fast_regime_only": fast_regime_only,
        "hmm_overlay_active": not fast_regime_only,
        "same_bar_exit_policy": str(getattr(config.INTRADAY, "same_bar_exit_policy", "conservative")),
        "rejected_signals": len(engine.rejected_signals),
        "rejected_by_reason": engine.rejected_by_reason(),
        "risk_rejected": _aggregate_risk_rejected(engine.rejected_signals),
        "risk_rejection_rows": _build_risk_rejection_log_rows(engine.rejected_signals),
        "same_bar_exits": int(engine.same_bar_exit_count),
        "ambiguous_same_bar_exits": int(engine.ambiguous_same_bar_exit_count),
        "fast_regime_rows": len(fast_regime_series),
        "strategy_diagnostics": strategy_diag_snapshot,
    }
    return eq_df, trades_df, regime_df, meta
