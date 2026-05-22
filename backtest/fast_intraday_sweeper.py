"""Fast deterministic intraday parameter sweeps.

This harness is for early-stage search only. Promising candidates still need
the exact ``main.py --backtest`` validation path before promotion.
"""

from __future__ import annotations

import argparse
import copy
import itertools
import json
import math
import os
import random
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence

import pandas as pd

import config
from backtest.discrete_engine import DiscreteBacktestEngine
from backtest.strategy_diagnostics import StrategyDiagnostics
from core.fast_regime import FastRegimeConfig, FastRegimeName
from core.intraday_strategies.context import FeeAssumptions, StrategyContext
from core.intraday_strategies.donchian_breakout import DonchianBreakoutStrategy
from core.intraday_strategies.indicators import (
    adx as calc_adx,
    atr as calc_atr,
    col,
    donchian_channel,
    ema,
    rolling_vwap_24h,
    resample_ohlcv,
)
from core.regime_strategies import Signal
from risk_manager import (
    REQUIRED_RISK_REJECTION_CODES,
    RISK_REJECT_UNKNOWN,
    PortfolioState,
    PositionState,
    RiskManager,
)


DONCHIAN_LOOKBACKS = (24, 36, 48, 72, 96, 144)
DONCHIAN_ATTRS = {
    "donchian_lookback_bars": "lookback_bars",
    "donchian_use_close_channel": "use_close_channel",
    "donchian_volume_multiple": "volume_multiple",
    "donchian_atr_expansion_min": "atr_expansion_min",
    "donchian_atr_expansion_max": "atr_expansion_max",
    "donchian_confirmation_mode": "confirmation_mode",
    "donchian_stop_mode": "stop_mode",
    "donchian_atr_stop_multiple": "atr_stop_multiple",
    "donchian_exit_mode": "exit_mode",
    "donchian_atr_tp_multiple": "atr_tp_multiple",
    "donchian_enable_trailing_atr": "enable_trailing_atr",
    "donchian_trailing_atr_multiple": "trailing_atr_multiple",
    "donchian_max_hold_bars": "max_hold_bars",
    "donchian_cooldown_bars": "cooldown_bars_after_stop",
}
SUMMARY_FIELDS = (
    "run_id",
    "strategy",
    "params_json",
    "start",
    "end",
    "commission_pct",
    "final_equity",
    "net_pnl",
    "gross_pnl",
    "fees",
    "fee_drag_ratio",
    "trade_count",
    "net_win_rate",
    "profit_factor",
    "average_net_trade",
    "average_winner",
    "average_loser",
    "max_drawdown",
    "stop_count",
    "take_profit_count",
    "time_stop_count",
    "trailing_stop_count",
    "same_bar_exits",
    "rejected_signals",
    "fee_edge_rejections",
    "position_size_rejections",
    "executed",
    "bars_checked",
    "regime_pass",
    "breakout_pass",
    "trend_filter_pass",
    "atr_expansion_pass",
    "volume_pass",
    "confirmation_pass",
    "tp_distance_pass",
    "fee_edge_pass",
    "classification",
    "promotion_score",
)


@dataclass
class PreparedIntradayData:
    symbol: str
    bars_1m: pd.DataFrame
    bars_signal_tf: pd.DataFrame
    bars_1h: pd.DataFrame
    fast_regime_series: pd.DataFrame
    indicators: Dict[str, pd.Series | pd.DataFrame]
    start: datetime
    end: datetime
    metadata: Dict[str, Any] = field(default_factory=dict)


def _to_utc_datetime(value: Any) -> datetime:
    ts = pd.Timestamp(value)
    if ts.tz is None:
        ts = ts.tz_localize(timezone.utc)
    else:
        ts = ts.tz_convert(timezone.utc)
    return ts.to_pydatetime()


def _normalize_bars(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    idx = pd.DatetimeIndex(out.index)
    if idx.tz is None:
        out.index = idx.tz_localize(timezone.utc)
    else:
        out.index = idx.tz_convert(timezone.utc)
    return out.sort_index()


def _precompute_fast_regimes(bars_signal: pd.DataFrame) -> pd.DataFrame:
    cfg = FastRegimeConfig()
    high = col(bars_signal, "high")
    low = col(bars_signal, "low")
    close = col(bars_signal, "close")
    adx_s = calc_adx(high, low, close, 14)
    atr_s = calc_atr(high, low, close, 14)
    atr_mean_s = atr_s.rolling(20, min_periods=20).mean()
    vwap_s = rolling_vwap_24h(bars_signal)

    raw_names: List[FastRegimeName] = []
    for i in range(len(bars_signal)):
        if i + 1 < int(cfg.min_bars):
            raw = FastRegimeName.NEUTRAL
        else:
            adx_val = float(adx_s.iloc[i])
            atr_now = float(atr_s.iloc[i])
            atr_mean = float(atr_mean_s.iloc[i])
            px = float(close.iloc[i])
            vwap_now = float(vwap_s.iloc[i])
            if not (atr_mean > 0):
                raw = FastRegimeName.NEUTRAL
            elif atr_now > float(cfg.atr_volatile_mult) * atr_mean:
                raw = FastRegimeName.VOLATILE_TRANSITION
            elif adx_val > float(cfg.adx_trend_threshold) and px > vwap_now and atr_now >= atr_mean:
                raw = FastRegimeName.BULL_TREND
            elif adx_val > float(cfg.adx_trend_threshold) and px < vwap_now and atr_now >= atr_mean:
                raw = FastRegimeName.BEAR_TREND
            elif adx_val < float(cfg.adx_range_threshold) and atr_now <= float(cfg.range_atr_contract_mult) * atr_mean:
                raw = FastRegimeName.RANGE_CRAB
            else:
                raw = FastRegimeName.NEUTRAL
        raw_names.append(raw)

    active = FastRegimeName.NEUTRAL
    pending: Optional[FastRegimeName] = None
    pending_count = 0
    rows: List[Dict[str, Any]] = []
    for ts, raw in zip(bars_signal.index, raw_names):
        if raw == active:
            pending = None
            pending_count = 0
        elif raw == pending:
            pending_count += 1
        else:
            pending = raw
            pending_count = 1
        if pending_count >= int(cfg.persistence_bars):
            active = raw
            pending = None
            pending_count = 0
        rows.append(
            {
                "timestamp": ts,
                "fast_regime": active.value,
                "fast_regime_raw": raw.value,
            }
        )
    return pd.DataFrame(rows).set_index("timestamp")


def _risk_counts(rows: List[Dict[str, Any]]) -> Dict[str, int]:
    counts = {str(code): 0 for code in REQUIRED_RISK_REJECTION_CODES}
    for row in rows:
        if str(row.get("reason")) != "risk_manager":
            continue
        code = str(row.get("risk_reject_code") or RISK_REJECT_UNKNOWN)
        counts[code] = int(counts.get(code, 0)) + 1
    return counts


def prepare_intraday_data(
    *,
    symbol: str,
    bars: pd.DataFrame,
    start: datetime,
    end: datetime,
    signal_timeframe: str = "5m",
    donchian_lookbacks: Sequence[int] = DONCHIAN_LOOKBACKS,
) -> PreparedIntradayData:
    bars_signal = _normalize_bars(bars)
    timeframe = str(signal_timeframe).lower()
    if timeframe in ("1m", "1min", "1minute"):
        bars_1m = bars_signal
    else:
        bars_1m = bars_signal
    bars_1h = resample_ohlcv(bars_signal, "1h")

    fast_regime_series = _precompute_fast_regimes(bars_signal)

    high = col(bars_signal, "high")
    low = col(bars_signal, "low")
    close = col(bars_signal, "close")
    volume = col(bars_signal, "volume")
    indicators: Dict[str, pd.Series | pd.DataFrame] = {
        "high": high,
        "low": low,
        "close": close,
        "volume": volume,
        "atr_14": calc_atr(high, low, close, 14),
        "vwap_24h": rolling_vwap_24h(bars_signal),
        "ema_50": ema(close, 50),
        "volume_median_20": volume.rolling(20, min_periods=20).median().shift(1),
    }
    indicators["atr_14_mean_20"] = indicators["atr_14"].rolling(20, min_periods=20).mean()
    for lb in sorted({int(x) for x in donchian_lookbacks}):
        indicators[f"donchian_close_{lb}"] = donchian_channel(high, low, close, lb, use_close=True)
        indicators[f"donchian_high_{lb}"] = donchian_channel(high, low, close, lb, use_close=False)

    return PreparedIntradayData(
        symbol=symbol,
        bars_1m=bars_1m,
        bars_signal_tf=bars_signal,
        bars_1h=bars_1h,
        fast_regime_series=fast_regime_series,
        indicators=indicators,
        start=start,
        end=end,
        metadata={"signal_timeframe": signal_timeframe, "rows": len(bars_signal)},
    )


def _donchian_cfg_from_params(params: Mapping[str, Any]) -> object:
    cfg = copy.deepcopy(config.INTRADAY.donchian_breakout)
    for key, attr in DONCHIAN_ATTRS.items():
        if key not in params:
            continue
        value = params[key]
        if attr in {"lookback_bars", "max_hold_bars", "cooldown_bars_after_stop"}:
            value = int(value)
        elif attr in {
            "volume_multiple",
            "atr_expansion_min",
            "atr_expansion_max",
            "atr_stop_multiple",
            "atr_tp_multiple",
            "trailing_atr_multiple",
        }:
            value = float(value)
        elif attr in {"use_close_channel", "enable_trailing_atr"}:
            value = bool(value) if isinstance(value, bool) else str(value).lower() in ("1", "true", "yes", "on")
        else:
            value = str(value).strip().lower()
        setattr(cfg, attr, value)
    if str(getattr(cfg, "exit_mode", "")).strip().lower() == "trailing_atr":
        cfg.enable_trailing_atr = True
    return cfg


def _apply_orchestrator_sizing(sig: Signal, active_regime: str) -> Signal:
    mult = 0.5 if active_regime == FastRegimeName.VOLATILE_TRANSITION.value else 1.0
    sig.position_size_pct *= mult
    sig.metadata = dict(sig.metadata or {})
    sig.metadata["fast_regime"] = active_regime
    sig.metadata["orchestrator_size_multiplier"] = mult
    if mult != 1.0:
        sig.reasoning = f"{sig.reasoning} | orchestrator size multiplier={mult:.2f}"
    return sig


def _portfolio_state(engine: DiscreteBacktestEngine, mark_px: float, initial_capital: float) -> PortfolioState:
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
        peak_equity = max(peak_equity, float(max(row.get("equity", initial_capital) for row in engine.equity_rows)))
    return PortfolioState(
        equity=current_equity,
        cash=float(engine.cash),
        buying_power=max(float(engine.cash), 0.0),
        positions=positions,
        peak_equity=peak_equity,
        daily_trades_count=int(len(engine.trades)),
        recent_signals=[],
    )


def _build_discrete_meta(
    *,
    engine: DiscreteBacktestEngine,
    strategy_diagnostics: StrategyDiagnostics,
    risk_approved_counts: Mapping[str, int],
    fast_regime_rows: int,
    fast_regime_only: bool,
) -> Dict[str, Any]:
    diag = strategy_diagnostics.snapshot()
    for sid, count in risk_approved_counts.items():
        diag.setdefault(sid, {})
        diag[sid]["risk_approved"] = int(diag[sid].get("risk_approved", 0)) + int(count)
    for sid, count in engine.filled_entries_by_strategy().items():
        diag.setdefault(sid, {})
        diag[sid]["executed"] = int(diag[sid].get("executed", 0)) + int(count)
    for sid, counts in engine.rejected_counts_by_strategy_reason().items():
        diag.setdefault(sid, {})
        if "cooldown" in counts:
            diag[sid]["cooldown_blocked"] = int(diag[sid].get("cooldown_blocked", 0)) + int(counts["cooldown"])
        if "existing_position" in counts:
            diag[sid]["existing_position_blocked"] = (
                int(diag[sid].get("existing_position_blocked", 0)) + int(counts["existing_position"])
            )
    for sid, counts in engine.trade_exit_counts_by_strategy().items():
        diag.setdefault(sid, {})
        diag[sid]["stopped_out"] = int(diag[sid].get("stopped_out", 0)) + int(
            counts.get("stop", 0) + counts.get("ambiguous_stop_first", 0)
        )
        diag[sid]["take_profit_hit"] = int(diag[sid].get("take_profit_hit", 0)) + int(counts.get("take_profit", 0))
        diag[sid]["time_stop_hit"] = int(diag[sid].get("time_stop_hit", 0)) + int(counts.get("time_stop", 0))
        diag[sid]["trailing_stop_hit"] = int(diag[sid].get("trailing_stop_hit", 0)) + int(
            counts.get("trailing_stop", 0)
        )
    return {
        "engine": "fast_discrete_replay",
        "strategy_mode": "donchian_breakout",
        "fast_regime_only": bool(fast_regime_only),
        "hmm_overlay_active": False,
        "hmm_skipped": bool(fast_regime_only),
        "same_bar_exit_policy": str(getattr(config.INTRADAY, "same_bar_exit_policy", "conservative")),
        "rejected_signals": len(engine.rejected_signals),
        "rejected_by_reason": engine.rejected_by_reason(),
        "risk_rejected": _risk_counts(engine.rejected_signals),
        "same_bar_exits": int(engine.same_bar_exit_count),
        "ambiguous_same_bar_exits": int(engine.ambiguous_same_bar_exit_count),
        "fast_regime_rows": int(fast_regime_rows),
        "strategy_diagnostics": diag,
    }


def run_donchian_fast_replay(
    prepared: PreparedIntradayData,
    params: Mapping[str, Any],
    *,
    initial_capital: float = 2_000.0,
    commission_pct: float = 0.0025,
    slippage_pct: Optional[float] = None,
    fill_delay_bars: int = 1,
    signal_eval_interval_minutes: int = 5,
    intraday_bar_minutes: int = 5,
    fast_regime_only: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    cfg = _donchian_cfg_from_params(params)
    slippage = float(config.BACKTEST.slippage_pct if slippage_pct is None else slippage_pct)
    engine = DiscreteBacktestEngine(
        initial_capital=initial_capital,
        commission_pct=commission_pct,
        slippage_pct=slippage,
        fill_delay_bars=fill_delay_bars,
        cooldown_bars_after_stop=int(config.INTRADAY.cooldown_bars_after_stop),
        strategy_cooldown_bars={"donchian_breakout": int(getattr(cfg, "cooldown_bars_after_stop", 12))},
        min_expected_edge_vs_fees=float(getattr(config.RISK, "min_expected_edge_vs_fees", 1.5)),
        same_bar_exit_policy=str(getattr(config.INTRADAY, "same_bar_exit_policy", "conservative")),
        symbol=prepared.symbol,
    )
    risk_manager = RiskManager()
    diag = StrategyDiagnostics()
    strategy = DonchianBreakoutStrategy(cfg)
    fee_assumptions = FeeAssumptions(commission_pct_per_side=commission_pct)
    eval_every = max(1, int(signal_eval_interval_minutes) // max(1, int(intraday_bar_minutes)))
    risk_approved_counts: Dict[str, int] = {}
    regime_rows: List[Dict[str, Any]] = []
    bars = prepared.bars_signal_tf

    for i, (ts, row) in enumerate(bars.iterrows()):
        open_px = float(row["open"])
        high_px = float(row["high"])
        low_px = float(row["low"])
        close_px = float(row["close"])
        fr = prepared.fast_regime_series.iloc[i]
        active = str(fr["fast_regime"])
        raw = str(fr["fast_regime_raw"])

        if i % eval_every == 0:
            ctx = StrategyContext(
                symbol=prepared.symbol,
                bars_1m=bars,
                bars_5m=bars,
                bars_1h=None,
                fast_regime=active,
                fast_regime_raw=raw,
                hmm_state=None,
                portfolio_equity=float(engine._equity(close_px)),
                portfolio_cash=float(engine.cash),
                fee_assumptions=fee_assumptions,
                bar_index=i,
                bar_timestamp=ts,
                extra={
                    "strategy_diagnostics": diag,
                    "prepared_indicators": prepared.indicators,
                    "current_pos": i,
                },
            )
            sig = strategy.evaluate(ctx)
            if sig is not None:
                sig = _apply_orchestrator_sizing(sig, active)
                decision = risk_manager.validate_signal(sig, _portfolio_state(engine, close_px, initial_capital))
                if not decision.approved:
                    engine.reject_signal(
                        reason="risk_manager",
                        bar_index=i,
                        signal=sig,
                        bar_time=ts,
                        details={
                            "risk_reject_reason": decision.rejection_reason,
                            "risk_reject_code": decision.rejection_code or RISK_REJECT_UNKNOWN,
                            "fast_regime": active,
                            "hmm_state": "disabled_fast_regime_only",
                            "portfolio_equity": float(engine._equity(close_px)),
                            "available_cash": float(engine.cash),
                            "open_positions": len(engine.positions),
                            **dict(decision.rejection_details or {}),
                        },
                    )
                else:
                    sid = str(getattr(sig, "strategy_name", "unknown"))
                    risk_approved_counts[sid] = int(risk_approved_counts.get(sid, 0)) + 1
                    engine.apply_signal(decision.modified_signal or sig, bar_index=i, bar_time=ts)

        engine.update_open_positions(
            bar_index=i,
            bar_time=ts,
            open_px=open_px,
            high_px=high_px,
            low_px=low_px,
            close_px=close_px,
        )
        regime_rows.append(
            {
                "timestamp": ts,
                "symbol": prepared.symbol,
                "regime_id": -1,
                "regime_name": "disabled_fast_regime_only",
                "confidence": 1.0,
                "fast_regime": active,
                "target_allocation": 0.0,
            }
        )

    eq_df = engine.equity_dataframe()
    trades_df = engine.trades_dataframe()
    regime_df = pd.DataFrame(regime_rows)
    meta = _build_discrete_meta(
        engine=engine,
        strategy_diagnostics=diag,
        risk_approved_counts=risk_approved_counts,
        fast_regime_rows=len(regime_rows),
        fast_regime_only=fast_regime_only,
    )
    return eq_df, trades_df, regime_df, meta


def _profit_factor(trades_df: pd.DataFrame) -> float:
    if trades_df.empty or "net_pnl" not in trades_df.columns:
        return 0.0
    winners = trades_df.loc[trades_df["net_pnl"] > 0, "net_pnl"]
    losers = trades_df.loc[trades_df["net_pnl"] < 0, "net_pnl"]
    loss_abs = abs(float(losers.sum()))
    if loss_abs <= 1e-12:
        return float("inf") if float(winners.sum()) > 0 else 0.0
    return float(winners.sum()) / loss_abs


def _max_drawdown(eq_df: pd.DataFrame) -> float:
    if eq_df.empty or "equity" not in eq_df.columns:
        return 0.0
    equity = eq_df["equity"].astype(float)
    peak = equity.cummax()
    dd = (equity / peak) - 1.0
    return abs(float(dd.min()))


def classify_result(row: Mapping[str, Any]) -> str:
    if float(row.get("net_pnl", 0.0)) <= 0.0:
        return "rejected_negative"
    if int(row.get("trade_count", 0)) < 5:
        return "rejected_low_trades"
    if int(row.get("same_bar_exits", 0)) > 1:
        return "rejected_same_bar"
    gross = float(row.get("gross_pnl", 0.0))
    if gross > 0.0 and float(row.get("fees", 0.0)) > gross:
        return "rejected_fee_drag"
    if float(row.get("average_net_trade", 0.0)) <= 0.0 or float(row.get("profit_factor", 0.0)) <= 1.2:
        return "rejected_negative"
    if float(row.get("commission_pct", 0.0)) >= 0.0025:
        return "tier_1_viable"
    return "scale_only_viable"


def promotion_score(row: Mapping[str, Any]) -> float:
    max_dd_penalty = float(row.get("max_drawdown", 0.0)) * 1_000.0
    same_bar_penalty = max(0, int(row.get("same_bar_exits", 0)) - 1) * 2.0
    low_trade_penalty = max(0, 8 - int(row.get("trade_count", 0))) * 2.0
    fee_drag_penalty = max(0.0, float(row.get("fee_drag_ratio", 0.0)) - 1.0) * 5.0
    return (
        float(row.get("net_pnl", 0.0))
        + float(row.get("average_net_trade", 0.0)) * 10.0
        - max_dd_penalty
        - same_bar_penalty
        - low_trade_penalty
        - fee_drag_penalty
    )


def summarize_fast_result(
    *,
    run_id: str,
    strategy: str,
    params: Mapping[str, Any],
    start: datetime,
    end: datetime,
    commission_pct: float,
    eq_df: pd.DataFrame,
    trades_df: pd.DataFrame,
    meta: Mapping[str, Any],
) -> Dict[str, Any]:
    gross_pnl = float(trades_df.get("gross_pnl", pd.Series(dtype=float)).sum()) if not trades_df.empty else 0.0
    fees = float(trades_df.get("fees", pd.Series(dtype=float)).sum()) if not trades_df.empty else 0.0
    net_pnl = float(trades_df.get("net_pnl", pd.Series(dtype=float)).sum()) if not trades_df.empty else 0.0
    if "net_pnl" in trades_df.columns and not trades_df.empty:
        winners = trades_df[trades_df["net_pnl"] > 0]
        losers = trades_df[trades_df["net_pnl"] < 0]
        net_win_rate = float((trades_df["net_pnl"] > 0).mean())
    else:
        winners = pd.DataFrame()
        losers = pd.DataFrame()
        net_win_rate = 0.0
    diag = dict((meta.get("strategy_diagnostics") or {}).get(strategy, {}))
    risk_rejected = dict(meta.get("risk_rejected") or {})
    row: Dict[str, Any] = {
        "run_id": run_id,
        "strategy": strategy,
        "params_json": json.dumps(dict(params), sort_keys=True),
        "start": pd.Timestamp(start).date().isoformat(),
        "end": pd.Timestamp(end).date().isoformat(),
        "commission_pct": float(commission_pct),
        "final_equity": float(eq_df["equity"].iloc[-1]) if not eq_df.empty and "equity" in eq_df.columns else 0.0,
        "net_pnl": net_pnl,
        "gross_pnl": gross_pnl,
        "fees": fees,
        "fee_drag_ratio": fees / abs(gross_pnl) if abs(gross_pnl) > 1e-9 else 0.0,
        "trade_count": int(len(trades_df)),
        "net_win_rate": net_win_rate,
        "profit_factor": _profit_factor(trades_df),
        "average_net_trade": net_pnl / float(len(trades_df)) if len(trades_df) else 0.0,
        "average_winner": float(winners["net_pnl"].mean()) if not winners.empty else 0.0,
        "average_loser": float(losers["net_pnl"].mean()) if not losers.empty else 0.0,
        "max_drawdown": _max_drawdown(eq_df),
        "stop_count": int((trades_df.get("exit_reason") == "stop").sum()) if "exit_reason" in trades_df.columns else 0,
        "take_profit_count": int((trades_df.get("exit_reason") == "take_profit").sum())
        if "exit_reason" in trades_df.columns
        else 0,
        "time_stop_count": int((trades_df.get("exit_reason") == "time_stop").sum())
        if "exit_reason" in trades_df.columns
        else 0,
        "trailing_stop_count": int((trades_df.get("exit_reason") == "trailing_stop").sum())
        if "exit_reason" in trades_df.columns
        else 0,
        "same_bar_exits": int(meta.get("same_bar_exits", 0)),
        "rejected_signals": int(meta.get("rejected_signals", 0)),
        "fee_edge_rejections": int(meta.get("rejected_by_reason", {}).get("fee_edge", 0))
        + int(diag.get("fee_edge_rejected", 0)),
        "position_size_rejections": int(risk_rejected.get("position_size_zero", 0)),
        "executed": int(diag.get("executed", 0)),
    }
    for key in (
        "bars_checked",
        "regime_pass",
        "breakout_pass",
        "trend_filter_pass",
        "atr_expansion_pass",
        "volume_pass",
        "confirmation_pass",
        "tp_distance_pass",
        "fee_edge_pass",
    ):
        row[key] = int(diag.get(key, 0))
    row["classification"] = classify_result(row)
    row["promotion_score"] = promotion_score(row)
    return row


def expand_grid(grid_spec: Mapping[str, Any]) -> List[Dict[str, Any]]:
    fixed = dict(grid_spec.get("fixed") or {})
    grid = dict(grid_spec.get("grid") or {})
    if not grid:
        return [fixed]
    keys = list(grid.keys())
    values = [v if isinstance(v, list) else [v] for v in grid.values()]
    out: List[Dict[str, Any]] = []
    for combo in itertools.product(*values):
        row = dict(fixed)
        row.update(dict(zip(keys, combo)))
        out.append(row)
    return out


def select_configs(
    configs: Sequence[Mapping[str, Any]],
    *,
    max_configs: Optional[int] = None,
    sample_configs: Optional[int] = None,
    random_seed: int = 42,
) -> List[Dict[str, Any]]:
    out = [dict(c) for c in configs]
    if sample_configs is not None and int(sample_configs) > 0 and int(sample_configs) < len(out):
        rng = random.Random(int(random_seed))
        out = rng.sample(out, int(sample_configs))
    if max_configs is not None and int(max_configs) > 0:
        out = out[: int(max_configs)]
    return out


def exact_command(
    *,
    params: Mapping[str, Any],
    start: str,
    end: str,
    fee: float,
    window: str,
) -> str:
    pieces = [
        "ASSET_MARKET=crypto python main.py --backtest",
        "--asset-market crypto",
        "--symbols BTC/USD",
        f"--start {start}",
        f"--end {end}",
        "--mode validation",
        "--strategy donchian_breakout",
        "--signal-timeframe 5m",
        f"--commission-pct {fee}",
        "--fast-regime-only",
    ]
    flag_map = {
        "donchian_lookback_bars": "--donchian-lookback-bars",
        "donchian_atr_tp_multiple": "--donchian-atr-tp-multiple",
        "donchian_atr_stop_multiple": "--donchian-atr-stop-multiple",
        "donchian_volume_multiple": "--donchian-volume-multiple",
        "donchian_atr_expansion_min": "--donchian-atr-expansion-min",
        "donchian_atr_expansion_max": "--donchian-atr-expansion-max",
        "donchian_confirmation_mode": "--donchian-confirmation-mode",
        "donchian_exit_mode": "--donchian-exit-mode",
        "donchian_max_hold_bars": "--donchian-max-hold-bars",
        "donchian_enable_trailing_atr": "--donchian-enable-trailing-atr",
        "donchian_trailing_atr_multiple": "--donchian-trailing-atr-multiple",
    }
    for key, flag in flag_map.items():
        if key in params:
            pieces.append(f"{flag} {params[key]}")
    pieces.append("--compare")
    return " ".join(pieces) + f"  # {window}"


def top_candidate_payload(row: Mapping[str, Any], *, rank: int) -> Dict[str, Any]:
    params = json.loads(str(row.get("params_json") or "{}"))
    fee = float(row.get("commission_pct", 0.0025))
    return {
        "candidate_id": f"donchian_{rank:05d}",
        "classification": row.get("classification"),
        "promotion_score": row.get("promotion_score"),
        "params": params,
        "exact_dev_command": exact_command(
            params=params,
            start="2026-02-18",
            end="2026-05-18",
            fee=fee,
            window="development",
        ),
        "exact_validation_command": exact_command(
            params=params,
            start="2025-11-18",
            end="2026-02-17",
            fee=fee,
            window="validation",
        ),
        "exact_full_command": exact_command(
            params=params,
            start="2024-01-01",
            end="2026-05-18",
            fee=fee,
            window="full",
        ),
    }


class DonchianFastSweepHarness:
    def __init__(
        self,
        prepared: PreparedIntradayData,
        *,
        initial_capital: float = 2_000.0,
        signal_eval_interval_minutes: int = 5,
        intraday_bar_minutes: int = 5,
        fast_regime_only: bool = True,
    ) -> None:
        self.prepared = prepared
        self.initial_capital = float(initial_capital)
        self.signal_eval_interval_minutes = int(signal_eval_interval_minutes)
        self.intraday_bar_minutes = int(intraday_bar_minutes)
        self.fast_regime_only = bool(fast_regime_only)

    def run_configs(self, configs: Sequence[Mapping[str, Any]]) -> List[Dict[str, Any]]:
        rows: List[Dict[str, Any]] = []
        for idx, params_in in enumerate(configs, start=1):
            params = dict(params_in)
            commission_pct = float(params.pop("commission_pct", 0.0025))
            eq_df, trades_df, _regime_df, meta = run_donchian_fast_replay(
                self.prepared,
                params,
                initial_capital=self.initial_capital,
                commission_pct=commission_pct,
                signal_eval_interval_minutes=self.signal_eval_interval_minutes,
                intraday_bar_minutes=self.intraday_bar_minutes,
                fast_regime_only=self.fast_regime_only,
            )
            row_params = dict(params)
            row_params["commission_pct"] = commission_pct
            rows.append(
                summarize_fast_result(
                    run_id=f"donchian_{idx:05d}",
                    strategy="donchian_breakout",
                    params=row_params,
                    start=self.prepared.start,
                    end=self.prepared.end,
                    commission_pct=commission_pct,
                    eq_df=eq_df,
                    trades_df=trades_df,
                    meta=meta,
                )
            )
        return rows

    def write_outputs(
        self,
        rows: Sequence[Mapping[str, Any]],
        output_dir: str | Path,
        *,
        top_n: int = 10,
        metadata: Optional[Mapping[str, Any]] = None,
    ) -> None:
        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        df = pd.DataFrame(list(rows), columns=list(SUMMARY_FIELDS))
        df.to_csv(out_dir / "sweep_summary.csv", index=False)
        (out_dir / "sweep_summary.json").write_text(json.dumps(list(rows), indent=2, default=str))
        ranked = sorted(rows, key=lambda r: float(r.get("promotion_score", -math.inf)), reverse=True)
        top = [top_candidate_payload(row, rank=i) for i, row in enumerate(ranked[:top_n], start=1)]
        (out_dir / "top_candidates.json").write_text(json.dumps(top, indent=2, default=str))
        run_meta = {
            "engine": "fast_intraday_sweep",
            "strategy": "donchian_breakout",
            "fast_regime_only": self.fast_regime_only,
            "hmm_skipped": self.fast_regime_only,
            "configs_tested": len(rows),
            "prepared_data": self.prepared.metadata,
            "promotion_score_formula": (
                "net_pnl + average_net_trade * 10 - max_drawdown*1000 "
                "- same_bar_penalty - low_trade_count_penalty - fee_drag_penalty"
            ),
        }
        run_meta.update(dict(metadata or {}))
        (out_dir / "run_metadata.json").write_text(json.dumps(run_meta, indent=2, default=str))


def run_fast_sweep_cli(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Fast intraday strategy sweep harness")
    parser.add_argument("--asset-market", choices=["equities", "crypto"], default=None)
    parser.add_argument("--symbols", required=True)
    parser.add_argument("--start", required=True)
    parser.add_argument("--end", required=True)
    parser.add_argument("--strategy", choices=["donchian_breakout"], required=True)
    parser.add_argument("--signal-timeframe", choices=["1m", "5m", "1Min", "5Min"], default="5m")
    parser.add_argument("--fast-regime-only", action="store_true")
    parser.add_argument("--sweep-config", required=True)
    parser.add_argument("--commission-pct", type=float, default=None)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--max-configs", type=int, default=None)
    parser.add_argument("--sample-configs", type=int, default=None)
    parser.add_argument("--random-seed", type=int, default=42)
    parser.add_argument("--initial-capital", type=float, default=None)
    parser.add_argument("--cache-dir", default=None)
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.asset_market is not None:
        os.environ["ASSET_MARKET"] = str(args.asset_market)
        import importlib

        importlib.reload(config)

    from backtest.backtester import AllocationBacktester

    start = _to_utc_datetime(args.start)
    end = _to_utc_datetime(args.end)
    symbol = [s.strip().upper() for s in str(args.symbols).split(",") if s.strip()][0]
    tf = str(args.signal_timeframe).lower()
    minutes = 1 if tf in ("1m", "1min") else 5
    grid_spec = json.loads(Path(args.sweep_config).read_text())
    configs = expand_grid(grid_spec)
    if args.commission_pct is not None:
        for cfg in configs:
            cfg["commission_pct"] = float(args.commission_pct)
    configs = select_configs(
        configs,
        max_configs=args.max_configs,
        sample_configs=args.sample_configs,
        random_seed=args.random_seed,
    )
    bt = AllocationBacktester(
        initial_capital=float(args.initial_capital or config.BACKTEST.initial_capital),
        commission_pct=float(args.commission_pct) if args.commission_pct is not None else None,
        mode="validation",
        signal_timeframe="1Min" if minutes == 1 else "5Min",
        intraday_bar_minutes=minutes,
        cache_dir=args.cache_dir,
        intraday_strategy=args.strategy,
        fast_regime_only=bool(args.fast_regime_only),
    )
    bars = bt.fetch_intraday_bars(symbol, start, end, minutes=minutes)
    lookbacks = set(DONCHIAN_LOOKBACKS)
    for cfg in configs:
        if "donchian_lookback_bars" in cfg:
            lookbacks.add(int(cfg["donchian_lookback_bars"]))
    prepared = prepare_intraday_data(
        symbol=symbol,
        bars=bars,
        start=start,
        end=end,
        signal_timeframe=args.signal_timeframe,
        donchian_lookbacks=sorted(lookbacks),
    )
    harness = DonchianFastSweepHarness(
        prepared,
        initial_capital=float(args.initial_capital or config.BACKTEST.initial_capital),
        intraday_bar_minutes=minutes,
        fast_regime_only=bool(args.fast_regime_only),
    )
    rows = harness.run_configs(configs)
    harness.write_outputs(
        rows,
        args.output_dir,
        metadata={
            "sweep_config": str(args.sweep_config),
            "sample_configs": args.sample_configs,
            "max_configs": args.max_configs,
            "random_seed": args.random_seed,
        },
    )
