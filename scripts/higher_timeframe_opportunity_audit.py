#!/usr/bin/env python3
"""Higher-timeframe BTC/USD opportunity audit (research-only).

This script compares 5m baseline against 15m/30m/1h event families and writes:
- data/research/higher_timeframe/higher_timeframe_event_study.csv
- data/research/higher_timeframe/higher_timeframe_event_summary.csv
- data/research/higher_timeframe/higher_timeframe_fee_sensitivity.csv
- data/research/higher_timeframe/higher_timeframe_regime_breakdown.json
- data/research/higher_timeframe/higher_timeframe_stage0_scorecard.csv
- data/research/higher_timeframe/higher_timeframe_report.md
"""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.fast_regime import FastRegimeClassifier, FastRegimeName
from core.intraday_strategies.indicators import adx as calc_adx
from core.intraday_strategies.indicators import atr as calc_atr
from core.intraday_strategies.indicators import bollinger_bands
from core.intraday_strategies.indicators import ema as calc_ema
from core.intraday_strategies.indicators import rsi as calc_rsi

OUTPUT_DIR = Path("data/research/higher_timeframe")
OUTPUT_EVENT_STUDY = OUTPUT_DIR / "higher_timeframe_event_study.csv"
OUTPUT_EVENT_SUMMARY = OUTPUT_DIR / "higher_timeframe_event_summary.csv"
OUTPUT_FEE_SENSITIVITY = OUTPUT_DIR / "higher_timeframe_fee_sensitivity.csv"
OUTPUT_REGIME_BREAKDOWN = OUTPUT_DIR / "higher_timeframe_regime_breakdown.json"
OUTPUT_STAGE0 = OUTPUT_DIR / "higher_timeframe_stage0_scorecard.csv"
OUTPUT_REPORT = OUTPUT_DIR / "higher_timeframe_report.md"

FEE_TIERS: tuple[dict[str, float], ...] = (
    {"taker_fee": 0.0025, "round_trip": 0.0050, "edge_gate_1_5x": 0.0075},
    {"taker_fee": 0.0020, "round_trip": 0.0040, "edge_gate_1_5x": 0.0060},
    {"taker_fee": 0.0015, "round_trip": 0.0030, "edge_gate_1_5x": 0.0045},
    {"taker_fee": 0.0010, "round_trip": 0.0020, "edge_gate_1_5x": 0.0030},
)

TIMEFRAME_CONFIG: dict[str, dict[str, object]] = {
    "5m": {
        "rule": "5min",
        "minutes": 5,
        "lookbacks": [8, 16, 24, 32, 48],
        "horizons": [3, 6, 12, 24, 48, 96],
    },
    "15m": {
        "rule": "15min",
        "minutes": 15,
        "lookbacks": [8, 16, 24, 32, 48],
        "horizons": [1, 2, 4, 8, 16],
    },
    "30m": {
        "rule": "30min",
        "minutes": 30,
        "lookbacks": [6, 12, 24, 36, 48],
        "horizons": [1, 2, 4, 8, 16],
    },
    "1h": {
        "rule": "1h",
        "minutes": 60,
        "lookbacks": [4, 8, 12, 24, 36],
        "horizons": [1, 2, 4, 8, 12, 24],
    },
}


@dataclass(frozen=True)
class WindowSpec:
    name: str
    kind: str
    start: pd.Timestamp
    end: pd.Timestamp
    diagnostic_only: bool = False


WINDOWS: tuple[WindowSpec, ...] = (
    WindowSpec("dev_2024_q1", "development", pd.Timestamp("2024-01-01", tz="UTC"), pd.Timestamp("2024-03-31 23:59:59", tz="UTC")),
    WindowSpec("dev_2024_q3", "development", pd.Timestamp("2024-07-01", tz="UTC"), pd.Timestamp("2024-09-30 23:59:59", tz="UTC")),
    WindowSpec("dev_2025_q1", "development", pd.Timestamp("2025-01-01", tz="UTC"), pd.Timestamp("2025-03-31 23:59:59", tz="UTC")),
    WindowSpec(
        "dev_2026_recent",
        "development_diagnostic",
        pd.Timestamp("2026-02-18", tz="UTC"),
        pd.Timestamp("2026-05-18 23:59:59", tz="UTC"),
        diagnostic_only=True,
    ),
    WindowSpec("val_2024_q2", "validation", pd.Timestamp("2024-04-01", tz="UTC"), pd.Timestamp("2024-06-30 23:59:59", tz="UTC")),
    WindowSpec("val_2024_q4", "validation", pd.Timestamp("2024-10-01", tz="UTC"), pd.Timestamp("2024-12-31 23:59:59", tz="UTC")),
    WindowSpec("val_2025_q2", "validation", pd.Timestamp("2025-04-01", tz="UTC"), pd.Timestamp("2025-06-30 23:59:59", tz="UTC")),
    WindowSpec("val_2025_q4", "validation", pd.Timestamp("2025-10-01", tz="UTC"), pd.Timestamp("2025-12-31 23:59:59", tz="UTC")),
    WindowSpec("holdout_2023", "holdout", pd.Timestamp("2023-01-01", tz="UTC"), pd.Timestamp("2023-12-31 23:59:59", tz="UTC")),
)


def _candidate_cache_dirs() -> list[Path]:
    return [
        Path("data/backtest_cache"),
        Path.home() / ".cache" / "trading-bot-v3" / "backtest_cache",
        Path("/tmp") / "trading-bot-v3-backtest-cache",
    ]


def _load_cached_btcusd_5m() -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    for cache_dir in _candidate_cache_dirs():
        if not cache_dir.exists():
            continue
        files = sorted(cache_dir.glob("*BTC_USD*5Min*.parquet")) + sorted(cache_dir.glob("*BTC_USD*5Min*.csv"))
        for fp in files:
            if fp.suffix == ".parquet":
                df = pd.read_parquet(fp)
            else:
                df = pd.read_csv(fp)
            if df.empty:
                continue
            cols = {str(c).lower(): c for c in df.columns}
            if "timestamp" in cols:
                ts_col = cols["timestamp"]
                df = df.copy()
                df[ts_col] = pd.to_datetime(df[ts_col], utc=True)
                df = df.sort_values(ts_col).set_index(ts_col)
            elif isinstance(df.index, pd.DatetimeIndex):
                if df.index.tz is None:
                    df.index = df.index.tz_localize("UTC")
                else:
                    df.index = df.index.tz_convert("UTC")
            else:
                continue
            keep = [c for c in ("open", "high", "low", "close", "volume", "fast_regime") if c in df.columns]
            if keep:
                frames.append(df[keep].copy())
    if not frames:
        raise FileNotFoundError("No cached BTC/USD 5m data found.")
    out = pd.concat(frames).sort_index()
    out = out[~out.index.duplicated(keep="last")]
    for col in ("open", "high", "low", "close", "volume"):
        if col not in out.columns:
            raise ValueError(f"Required OHLCV column missing: {col}")
    out[["open", "high", "low", "close", "volume"]] = out[["open", "high", "low", "close", "volume"]].astype(float)
    return out.dropna(subset=["open", "high", "low", "close", "volume"])


def _rolling_vwap(df: pd.DataFrame, bars_24h: int) -> pd.Series:
    pv = (df["close"] * df["volume"]).rolling(bars_24h, min_periods=max(1, bars_24h // 8)).sum()
    vol = df["volume"].rolling(bars_24h, min_periods=max(1, bars_24h // 8)).sum()
    return pv / vol.replace(0.0, np.nan)


def _fast_regime_series(df: pd.DataFrame) -> pd.Series:
    if "fast_regime" in df.columns and df["fast_regime"].notna().any():
        return df["fast_regime"].astype(str).fillna(FastRegimeName.NEUTRAL.value)

    cfg = FastRegimeClassifier().cfg
    high = df["high"].astype(float)
    low = df["low"].astype(float)
    close = df["close"].astype(float)
    adx = calc_adx(high, low, close, 14)
    atr = calc_atr(high, low, close, 14)
    atr_mean = atr.rolling(20, min_periods=20).mean()
    vwap = _rolling_vwap(df, bars_24h=288)

    raw: list[str] = []
    for i in range(len(df)):
        if i + 1 < cfg.min_bars:
            raw.append(FastRegimeName.NEUTRAL.value)
            continue
        atr_mean_i = float(atr_mean.iloc[i]) if np.isfinite(atr_mean.iloc[i]) else np.nan
        adx_i = float(adx.iloc[i]) if np.isfinite(adx.iloc[i]) else np.nan
        atr_i = float(atr.iloc[i]) if np.isfinite(atr.iloc[i]) else np.nan
        px_i = float(close.iloc[i]) if np.isfinite(close.iloc[i]) else np.nan
        vwap_i = float(vwap.iloc[i]) if np.isfinite(vwap.iloc[i]) else np.nan
        if not (np.isfinite(atr_mean_i) and atr_mean_i > 0 and np.isfinite(adx_i) and np.isfinite(atr_i)):
            raw.append(FastRegimeName.NEUTRAL.value)
            continue
        if atr_i > cfg.atr_volatile_mult * atr_mean_i:
            raw.append(FastRegimeName.VOLATILE_TRANSITION.value)
        elif adx_i > cfg.adx_trend_threshold and px_i > vwap_i and atr_i >= atr_mean_i:
            raw.append(FastRegimeName.BULL_TREND.value)
        elif adx_i > cfg.adx_trend_threshold and px_i < vwap_i and atr_i >= atr_mean_i:
            raw.append(FastRegimeName.BEAR_TREND.value)
        elif adx_i < cfg.adx_range_threshold and atr_i <= cfg.range_atr_contract_mult * atr_mean_i:
            raw.append(FastRegimeName.RANGE_CRAB.value)
        else:
            raw.append(FastRegimeName.NEUTRAL.value)

    active = FastRegimeName.NEUTRAL.value
    pending: str | None = None
    pending_count = 0
    smoothed: list[str] = []
    for raw_label in raw:
        if raw_label == active:
            pending = None
            pending_count = 0
            smoothed.append(active)
            continue
        if raw_label == pending:
            pending_count += 1
        else:
            pending = raw_label
            pending_count = 1
        if pending_count >= cfg.persistence_bars:
            active = raw_label
            pending = None
            pending_count = 0
        smoothed.append(active)
    return pd.Series(smoothed, index=df.index, name="fast_regime")


def _resample_from_5m(df5m: pd.DataFrame, tf: str) -> pd.DataFrame:
    cfg = TIMEFRAME_CONFIG[tf]
    rule = str(cfg["rule"])
    minutes = int(cfg["minutes"])

    if tf == "5m":
        out = df5m[["open", "high", "low", "close", "volume", "fast_regime"]].copy()
        return out

    ratio = max(1, minutes // 5)
    grouped = df5m.resample(rule, label="right", closed="right")
    out = pd.DataFrame(
        {
            "open": grouped["open"].first(),
            "high": grouped["high"].max(),
            "low": grouped["low"].min(),
            "close": grouped["close"].last(),
            "volume": grouped["volume"].sum(),
            "fast_regime": grouped["fast_regime"].last(),
            "_count": grouped["close"].count(),
        }
    )
    out = out[out["_count"] >= ratio].drop(columns="_count")
    return out.dropna(subset=["open", "high", "low", "close", "volume"])


def _add_forward_fields(df: pd.DataFrame, horizons: Iterable[int]) -> pd.DataFrame:
    out = df.copy()
    close = out["close"]
    high = out["high"]
    low = out["low"]
    for h in horizons:
        out[f"forward_return_{h}"] = close.shift(-h) / close - 1.0
        out[f"mfe_{h}"] = high.shift(-1).rolling(h, min_periods=h).max().shift(-(h - 1)) / close - 1.0
        out[f"mae_{h}"] = low.shift(-1).rolling(h, min_periods=h).min().shift(-(h - 1)) / close - 1.0
    return out


def _safe_ratio(num: float, den: float) -> float:
    if not (np.isfinite(num) and np.isfinite(den) and den != 0.0):
        return np.nan
    return float(num / den)


def _break_even_hit_rate(avg_winner: float, avg_loser: float, round_trip_fee: float) -> float:
    if not (np.isfinite(avg_winner) and np.isfinite(avg_loser)):
        return np.nan
    if avg_winner <= 0.0 or avg_loser >= 0.0:
        return np.nan
    denom = avg_winner - avg_loser
    if denom <= 0.0:
        return np.nan
    return float((round_trip_fee - avg_loser) / denom)


def _metric_base(fr: pd.Series, mfe: pd.Series, mae: pd.Series, regimes: pd.Series) -> dict[str, object]:
    n = int(fr.shape[0])
    if n == 0:
        return {
            "sample_count": 0,
            "mean_forward_return": np.nan,
            "median_forward_return": np.nan,
            "p25_forward_return": np.nan,
            "p75_forward_return": np.nan,
            "hit_rate_positive": np.nan,
            "hit_rate_above_0_30pct": np.nan,
            "hit_rate_above_0_45pct": np.nan,
            "hit_rate_above_0_60pct": np.nan,
            "hit_rate_above_0_75pct": np.nan,
            "mean_mfe": np.nan,
            "median_mfe": np.nan,
            "mean_mae": np.nan,
            "median_mae": np.nan,
            "mfe_mae_ratio": np.nan,
            "avg_winner": np.nan,
            "avg_loser": np.nan,
            "regime_breakdown": "{}",
        }
    winners = fr[fr > 0.0]
    losers = fr[fr <= 0.0]
    avg_winner = float(winners.mean()) if not winners.empty else np.nan
    avg_loser = float(losers.mean()) if not losers.empty else np.nan
    mean_mfe = float(mfe.mean()) if len(mfe) else np.nan
    mean_mae = float(mae.mean()) if len(mae) else np.nan
    mean_abs_mae = float(np.abs(mean_mae)) if np.isfinite(mean_mae) else np.nan
    reg_counts = regimes.astype(str).value_counts(dropna=False).sort_index()
    return {
        "sample_count": n,
        "mean_forward_return": float(fr.mean()),
        "median_forward_return": float(fr.median()),
        "p25_forward_return": float(fr.quantile(0.25)),
        "p75_forward_return": float(fr.quantile(0.75)),
        "hit_rate_positive": float((fr > 0.0).mean()),
        "hit_rate_above_0_30pct": float((fr > 0.0030).mean()),
        "hit_rate_above_0_45pct": float((fr > 0.0045).mean()),
        "hit_rate_above_0_60pct": float((fr > 0.0060).mean()),
        "hit_rate_above_0_75pct": float((fr > 0.0075).mean()),
        "mean_mfe": mean_mfe,
        "median_mfe": float(mfe.median()) if len(mfe) else np.nan,
        "mean_mae": mean_mae,
        "median_mae": float(mae.median()) if len(mae) else np.nan,
        "mfe_mae_ratio": _safe_ratio(mean_mfe, mean_abs_mae),
        "avg_winner": avg_winner,
        "avg_loser": avg_loser,
        "regime_breakdown": json.dumps({str(k): int(v) for k, v in reg_counts.items()}, sort_keys=True),
    }


def _build_event_masks(df: pd.DataFrame, tf: str) -> list[dict[str, object]]:
    cfg = TIMEFRAME_CONFIG[tf]
    lookbacks = [int(v) for v in cfg["lookbacks"]]
    minutes = int(cfg["minutes"])
    bars_24h = max(1, int((24 * 60) / minutes))
    bars_day = max(8, int((24 * 60) / minutes))

    close = df["close"]
    high = df["high"]
    low = df["low"]
    open_ = df["open"]
    volume = df["volume"]

    ema9 = calc_ema(close, 9)
    ema21 = calc_ema(close, 21)
    ema50 = calc_ema(close, 50)
    rsi14 = calc_rsi(close, 14)
    atr14 = calc_atr(high, low, close, 14)
    vwap = _rolling_vwap(df, bars_24h=bars_24h)
    bb = bollinger_bands(close, 20, 2.0)
    bb_lower = bb["bb_lower"]

    masks: list[dict[str, object]] = []

    for n in lookbacks:
        prior_high_close = close.shift(1).rolling(n, min_periods=n).max()
        prior_high_high = high.shift(1).rolling(n, min_periods=n).max()
        prior_low_low = low.shift(1).rolling(n, min_periods=n).min()

        breakout_close = (close > prior_high_close).fillna(False)
        masks.append(
            {
                "family": "breakout_local_high_continuation",
                "event_type": "close_gt_prior_n_highest_close",
                "lookback": n,
                "mask": breakout_close,
            }
        )
        breakout_high = (close > prior_high_high).fillna(False)
        masks.append(
            {
                "family": "breakout_local_high_continuation",
                "event_type": "close_gt_prior_n_highest_high",
                "lookback": n,
                "mask": breakout_high,
            }
        )
        prev_breakout = (close.shift(1) > high.shift(2).rolling(n, min_periods=n).max()).fillna(False)
        next_confirm = (prev_breakout & (high > high.shift(1)) & (close > close.shift(1))).fillna(False)
        masks.append(
            {
                "family": "breakout_local_high_continuation",
                "event_type": "next_bar_confirmed_high_breakout",
                "lookback": n,
                "mask": next_confirm,
            }
        )
        bar_range = ((high - low) / close.replace(0.0, np.nan)).clip(lower=0.0)
        compression_q20 = bar_range.shift(1).rolling(n, min_periods=n).quantile(0.20)
        compression = (bar_range.shift(1) <= compression_q20).fillna(False)
        range_break = (compression & (close > prior_high_high)).fillna(False)
        masks.append(
            {
                "family": "breakout_local_high_continuation",
                "event_type": "range_compression_then_high_breakout",
                "lookback": n,
                "mask": range_break,
            }
        )

        local_reclaim = ((low.shift(1) <= prior_low_low.shift(1)) & (close > high.shift(1))).fillna(False)
        masks.append(
            {
                "family": "local_low_reclaim",
                "event_type": "local_n_bar_low_then_close_above_prior_high",
                "lookback": n,
                "mask": local_reclaim,
            }
        )
        lower_bb_reclaim = ((close.shift(1) < bb_lower.shift(1)) & (close > bb_lower)).fillna(False)
        masks.append(
            {
                "family": "local_low_reclaim",
                "event_type": "lower_bollinger_reclaim",
                "lookback": n,
                "mask": lower_bb_reclaim,
            }
        )
        vwap_reclaim = ((close.shift(1) <= vwap.shift(1)) & (close > vwap)).fillna(False)
        masks.append(
            {
                "family": "local_low_reclaim",
                "event_type": "vwap_reclaim",
                "lookback": n,
                "mask": vwap_reclaim,
            }
        )
        extension = close.shift(1) < (ema9.shift(1) * 0.995)
        ema9_reclaim = ((close.shift(1) <= ema9.shift(1)) & (close > ema9) & extension).fillna(False)
        masks.append(
            {
                "family": "local_low_reclaim",
                "event_type": "ema9_reclaim_after_extension",
                "lookback": n,
                "mask": ema9_reclaim,
            }
        )
        rsi_reclaim = ((rsi14.shift(1) < 30.0) & (rsi14 >= 35.0) & (close > close.shift(1))).fillna(False)
        masks.append(
            {
                "family": "local_low_reclaim",
                "event_type": "rsi_reclaim",
                "lookback": n,
                "mask": rsi_reclaim,
            }
        )

        pullback_ema21 = ((close.shift(1) > ema21.shift(1)) & (low <= ema21) & (close > ema21)).fillna(False)
        masks.append(
            {
                "family": "trend_pullback",
                "event_type": "pullback_to_ema21",
                "lookback": n,
                "mask": pullback_ema21,
            }
        )
        pullback_vwap = ((close.shift(1) > vwap.shift(1)) & (low <= vwap) & (close > vwap)).fillna(False)
        masks.append(
            {
                "family": "trend_pullback",
                "event_type": "pullback_to_vwap",
                "lookback": n,
                "mask": pullback_vwap,
            }
        )
        below_reclaim_ema21 = ((close.shift(1) < ema21.shift(1)) & (close > ema21)).fillna(False)
        masks.append(
            {
                "family": "trend_pullback",
                "event_type": "close_below_then_reclaim_ema21",
                "lookback": n,
                "mask": below_reclaim_ema21,
            }
        )
        below_reclaim_vwap = ((close.shift(1) < vwap.shift(1)) & (close > vwap)).fillna(False)
        masks.append(
            {
                "family": "trend_pullback",
                "event_type": "close_below_then_reclaim_vwap",
                "lookback": n,
                "mask": below_reclaim_vwap,
            }
        )
        pullback_3bar = (
            (close.shift(3) > close.shift(2))
            & (close.shift(2) > close.shift(1))
            & (close > open_)
            & (close > close.shift(1))
        ).fillna(False)
        masks.append(
            {
                "family": "trend_pullback",
                "event_type": "three_bar_pullback_then_bullish_close",
                "lookback": n,
                "mask": pullback_3bar,
            }
        )

    # Simple regime baselines.
    for state in sorted(df["fast_regime"].dropna().astype(str).unique().tolist()):
        masks.append(
            {
                "family": "simple_regime_baseline",
                "event_type": f"fast_regime_state_{state}",
                "lookback": 0,
                "mask": (df["fast_regime"].astype(str) == state).fillna(False),
            }
        )
    masks.append(
        {
            "family": "simple_regime_baseline",
            "event_type": "price_above_vwap",
            "lookback": 0,
            "mask": (close > vwap).fillna(False),
        }
    )
    masks.append(
        {
            "family": "simple_regime_baseline",
            "event_type": "price_below_vwap",
            "lookback": 0,
            "mask": (close <= vwap).fillna(False),
        }
    )
    masks.append(
        {
            "family": "simple_regime_baseline",
            "event_type": "price_above_ema50",
            "lookback": 0,
            "mask": (close > ema50).fillna(False),
        }
    )
    masks.append(
        {
            "family": "simple_regime_baseline",
            "event_type": "price_below_ema50",
            "lookback": 0,
            "mask": (close <= ema50).fillna(False),
        }
    )

    atr_pct = atr14 / close.replace(0.0, np.nan)
    atr_q25 = atr_pct.rolling(bars_day, min_periods=max(8, bars_day // 4)).quantile(0.25)
    atr_q50 = atr_pct.rolling(bars_day, min_periods=max(8, bars_day // 4)).quantile(0.50)
    atr_q75 = atr_pct.rolling(bars_day, min_periods=max(8, bars_day // 4)).quantile(0.75)
    atr_b1 = (atr_pct <= atr_q25).fillna(False)
    atr_b2 = ((atr_pct > atr_q25) & (atr_pct <= atr_q50)).fillna(False)
    atr_b3 = ((atr_pct > atr_q50) & (atr_pct <= atr_q75)).fillna(False)
    atr_b4 = (atr_pct > atr_q75).fillna(False)
    masks.extend(
        [
            {"family": "simple_regime_baseline", "event_type": "atr_expansion_bucket_q1", "lookback": 0, "mask": atr_b1},
            {"family": "simple_regime_baseline", "event_type": "atr_expansion_bucket_q2", "lookback": 0, "mask": atr_b2},
            {"family": "simple_regime_baseline", "event_type": "atr_expansion_bucket_q3", "lookback": 0, "mask": atr_b3},
            {"family": "simple_regime_baseline", "event_type": "atr_expansion_bucket_q4", "lookback": 0, "mask": atr_b4},
        ]
    )

    vol_q25 = volume.rolling(bars_day, min_periods=max(8, bars_day // 4)).quantile(0.25)
    vol_q50 = volume.rolling(bars_day, min_periods=max(8, bars_day // 4)).quantile(0.50)
    vol_q75 = volume.rolling(bars_day, min_periods=max(8, bars_day // 4)).quantile(0.75)
    vol_b1 = (volume <= vol_q25).fillna(False)
    vol_b2 = ((volume > vol_q25) & (volume <= vol_q50)).fillna(False)
    vol_b3 = ((volume > vol_q50) & (volume <= vol_q75)).fillna(False)
    vol_b4 = (volume > vol_q75).fillna(False)
    masks.extend(
        [
            {"family": "simple_regime_baseline", "event_type": "volume_percentile_bucket_q1", "lookback": 0, "mask": vol_b1},
            {"family": "simple_regime_baseline", "event_type": "volume_percentile_bucket_q2", "lookback": 0, "mask": vol_b2},
            {"family": "simple_regime_baseline", "event_type": "volume_percentile_bucket_q3", "lookback": 0, "mask": vol_b3},
            {"family": "simple_regime_baseline", "event_type": "volume_percentile_bucket_q4", "lookback": 0, "mask": vol_b4},
        ]
    )

    hour_utc = df.index.hour
    for h in range(24):
        masks.append(
            {
                "family": "simple_regime_baseline",
                "event_type": f"hour_utc_{h:02d}",
                "lookback": 0,
                "mask": (hour_utc == h),
            }
        )
    return masks


def _horizon_hours(tf_minutes: int, horizon_bars: int) -> float:
    return (tf_minutes * horizon_bars) / 60.0


def _hit_rate_for_hurdle(fr: pd.Series, hurdle: float) -> float:
    if fr.empty:
        return np.nan
    return float((fr > hurdle).mean())


def _summarize_event_rows(event_study: pd.DataFrame) -> pd.DataFrame:
    if event_study.empty:
        return pd.DataFrame()

    keys = ["timeframe", "event_family", "event_type", "lookback", "horizon_bars", "horizon_hours"]
    grouped = event_study.groupby(keys, dropna=False, sort=False)
    rows: list[dict[str, object]] = []
    for key, grp in grouped:
        dev_core = grp[(grp["window_kind"] == "development") & (grp["window_label"] != "dev_2026_recent") & (grp["taker_fee"] == 0.0025)]
        dev_diag = grp[(grp["window_label"] == "dev_2026_recent") & (grp["taker_fee"] == 0.0025)]
        val = grp[(grp["window_kind"] == "validation") & (grp["taker_fee"] == 0.0025)]
        row = {
            "timeframe": key[0],
            "event_family": key[1],
            "event_type": key[2],
            "lookback": int(key[3]),
            "horizon_bars": int(key[4]),
            "horizon_hours": float(key[5]),
            "dev_core_sample_count": int(dev_core["sample_count"].sum()) if not dev_core.empty else 0,
            "dev_core_mean_return": float(np.average(dev_core["mean_forward_return"], weights=dev_core["sample_count"]))
            if not dev_core.empty and dev_core["sample_count"].sum() > 0
            else np.nan,
            "dev_core_median_of_medians": float(dev_core["median_forward_return"].median()) if not dev_core.empty else np.nan,
            "validation_sample_count": int(val["sample_count"].sum()) if not val.empty else 0,
            "validation_mean_return": float(np.average(val["mean_forward_return"], weights=val["sample_count"]))
            if not val.empty and val["sample_count"].sum() > 0
            else np.nan,
            "validation_median_of_medians": float(val["median_forward_return"].median()) if not val.empty else np.nan,
            "diag_dev_2026_mean_return": float(np.average(dev_diag["mean_forward_return"], weights=dev_diag["sample_count"]))
            if not dev_diag.empty and dev_diag["sample_count"].sum() > 0
            else np.nan,
            "diag_dev_2026_sample_count": int(dev_diag["sample_count"].sum()) if not dev_diag.empty else 0,
        }
        rows.append(row)
    out = pd.DataFrame(rows)
    return out.sort_values(["validation_mean_return", "dev_core_mean_return"], ascending=False).reset_index(drop=True)


def _stage0_scorecard(event_study: pd.DataFrame) -> pd.DataFrame:
    if event_study.empty:
        return pd.DataFrame()

    key_cols = ["timeframe", "event_family", "event_type", "lookback", "horizon_bars", "horizon_hours"]
    candidates = event_study[key_cols].drop_duplicates().reset_index(drop=True)
    val_windows = ["val_2024_q2", "val_2024_q4", "val_2025_q2", "val_2025_q4"]
    rows: list[dict[str, object]] = []

    for _, c in candidates.iterrows():
        sel = np.ones(len(event_study), dtype=bool)
        for col in key_cols:
            sel &= event_study[col].to_numpy() == c[col]
        chunk = event_study.loc[sel].copy()

        dev_non_diag = chunk[(chunk["window_kind"] == "development") & (chunk["window_label"] != "dev_2026_recent") & (chunk["taker_fee"] == 0.0025)]
        if dev_non_diag.empty:
            continue
        total_dev_n = float(dev_non_diag["sample_count"].sum())
        if total_dev_n <= 0:
            continue
        weights = dev_non_diag["sample_count"].astype(float).to_numpy()
        pooled_dev_mean = float(np.average(dev_non_diag["mean_forward_return"], weights=weights))
        pooled_dev_median = float(np.average(dev_non_diag["median_forward_return"], weights=weights))
        pooled_dev_p25 = float(np.average(dev_non_diag["p25_forward_return"], weights=weights))
        pooled_dev_mfe_mae = float(np.average(dev_non_diag["mfe_mae_ratio"], weights=weights))
        pooled_dev_hit_075 = float(np.average(dev_non_diag["hit_rate_above_0_75pct"], weights=weights))

        # Regime concentration check on pooled dev.
        regime_counts: dict[str, int] = {}
        for _, r in dev_non_diag.iterrows():
            rb = json.loads(str(r["regime_breakdown"]))
            for k, v in rb.items():
                regime_counts[k] = regime_counts.get(k, 0) + int(v)
        total_reg = int(sum(regime_counts.values()))
        max_regime_share = max((v / total_reg for v in regime_counts.values()), default=np.nan) if total_reg > 0 else np.nan
        regime_ok = bool(np.isfinite(max_regime_share) and max_regime_share <= 0.70)

        fee_passes = 0
        current_fee_pass = False
        any_lower_fee_pass = False
        for tier in FEE_TIERS:
            taker = float(tier["taker_fee"])
            tier_chunk = chunk[
                (chunk["window_kind"] == "development")
                & (chunk["window_label"] != "dev_2026_recent")
                & (chunk["taker_fee"] == taker)
            ]
            if tier_chunk.empty or tier_chunk["sample_count"].sum() <= 0:
                continue
            tw = tier_chunk["sample_count"].astype(float).to_numpy()
            mean_fr = float(np.average(tier_chunk["mean_forward_return"], weights=tw))
            hit_edge = float(np.average(tier_chunk["pct_events_above_edge_gate_1_5x"], weights=tw))
            pass_tier = bool(mean_fr > float(tier["round_trip"]) and hit_edge >= 0.35)
            if pass_tier:
                fee_passes += 1
            if taker == 0.0025:
                current_fee_pass = pass_tier
            elif pass_tier:
                any_lower_fee_pass = True

        val_pass_map: dict[str, bool] = {}
        for vw in val_windows:
            vw_chunk = chunk[(chunk["window_label"] == vw) & (chunk["taker_fee"] == 0.0025)]
            if vw_chunk.empty:
                val_pass_map[vw] = False
                continue
            n_v = float(vw_chunk["sample_count"].sum())
            if n_v < 30:
                val_pass_map[vw] = False
                continue
            ww = vw_chunk["sample_count"].astype(float).to_numpy()
            med_v = float(np.average(vw_chunk["median_forward_return"], weights=ww))
            p25_v = float(np.average(vw_chunk["p25_forward_return"], weights=ww))
            val_pass_map[vw] = bool(med_v > 0.0 and p25_v > -0.006)
        passed_windows = int(sum(1 for v in val_pass_map.values() if v))
        validation_consistent = passed_windows >= 3

        gate_sample = total_dev_n >= 200
        gate_median = pooled_dev_median > 0.0
        gate_p25 = pooled_dev_p25 > -0.006
        gate_mfe_mae = pooled_dev_mfe_mae >= 1.10
        gate_hit_075 = pooled_dev_hit_075 >= 0.35
        gate_fee_tiers = fee_passes >= 3

        if gate_sample and gate_median and gate_p25 and gate_mfe_mae and gate_fee_tiers and regime_ok and validation_consistent and current_fee_pass and gate_hit_075:
            classification = "stage0_pass"
        elif gate_sample and gate_median and gate_p25 and gate_mfe_mae and regime_ok and validation_consistent and any_lower_fee_pass:
            classification = "scale_only_candidate"
        elif not gate_sample:
            classification = "insufficient_sample"
        else:
            classification = "not_viable"

        rows.append(
            {
                "timeframe": c["timeframe"],
                "event_family": c["event_family"],
                "event_type": c["event_type"],
                "lookback": int(c["lookback"]),
                "horizon_bars": int(c["horizon_bars"]),
                "horizon_hours": float(c["horizon_hours"]),
                "dev_sample_count_pooled": int(total_dev_n),
                "dev_mean_forward_return": pooled_dev_mean,
                "dev_median_forward_return": pooled_dev_median,
                "dev_p25_forward_return": pooled_dev_p25,
                "dev_mfe_mae_ratio": pooled_dev_mfe_mae,
                "dev_hit_rate_above_0_75pct": pooled_dev_hit_075,
                "gate_sample_count_gte_200": gate_sample,
                "gate_median_gt_0": gate_median,
                "gate_p25_gt_neg_0_60pct": gate_p25,
                "gate_mfe_mae_gte_1_10": gate_mfe_mae,
                "gate_hit_rate_above_0_75pct_gte_35": gate_hit_075,
                "gate_passes_at_least_3_fee_tiers": gate_fee_tiers,
                "fee_tier_pass_count": fee_passes,
                "current_fee_tier_pass": current_fee_pass,
                "lower_fee_tier_pass": any_lower_fee_pass,
                "max_regime_share": max_regime_share,
                "gate_not_concentrated_over_70pct": regime_ok,
                "val_2024_q2_pass": bool(val_pass_map["val_2024_q2"]),
                "val_2024_q4_pass": bool(val_pass_map["val_2024_q4"]),
                "val_2025_q2_pass": bool(val_pass_map["val_2025_q2"]),
                "val_2025_q4_pass": bool(val_pass_map["val_2025_q4"]),
                "validation_passed_windows": passed_windows,
                "gate_validation_consistent": validation_consistent,
                "classification": classification,
            }
        )

    out = pd.DataFrame(rows)
    if out.empty:
        return out
    return out.sort_values(
        ["classification", "dev_mean_forward_return", "dev_sample_count_pooled"],
        ascending=[True, False, False],
    ).reset_index(drop=True)


def _fee_sensitivity(stage0: pd.DataFrame, event_study: pd.DataFrame) -> pd.DataFrame:
    if stage0.empty or event_study.empty:
        return pd.DataFrame()

    key_cols = ["timeframe", "event_family", "event_type", "lookback", "horizon_bars", "horizon_hours"]
    cand = stage0[stage0["classification"].isin(["stage0_pass", "scale_only_candidate"])][key_cols].drop_duplicates()
    if cand.empty:
        # fallback: include top 10 by dev mean return
        cand = stage0.sort_values("dev_mean_forward_return", ascending=False).head(10)[key_cols].drop_duplicates()

    rows: list[dict[str, object]] = []
    for _, c in cand.iterrows():
        sel = np.ones(len(event_study), dtype=bool)
        for col in key_cols:
            sel &= event_study[col].to_numpy() == c[col]
        chunk = event_study.loc[sel]
        for tier in FEE_TIERS:
            t = float(tier["taker_fee"])
            x = chunk[
                (chunk["window_kind"] == "validation")
                & (chunk["taker_fee"] == t)
                & (chunk["window_label"].isin(["val_2024_q2", "val_2024_q4", "val_2025_q2", "val_2025_q4"]))
            ]
            if x.empty or x["sample_count"].sum() <= 0:
                continue
            w = x["sample_count"].astype(float).to_numpy()
            rows.append(
                {
                    **{k: c[k] for k in key_cols},
                    "taker_fee": t,
                    "round_trip": float(tier["round_trip"]),
                    "edge_gate_1_5x": float(tier["edge_gate_1_5x"]),
                    "validation_sample_count": int(x["sample_count"].sum()),
                    "validation_mean_forward_return": float(np.average(x["mean_forward_return"], weights=w)),
                    "validation_median_forward_return": float(np.average(x["median_forward_return"], weights=w)),
                    "validation_hit_rate_above_edge_gate_1_5x": float(np.average(x["pct_events_above_edge_gate_1_5x"], weights=w)),
                    "validation_net_edge_vs_round_trip": float(np.average(x["mean_forward_return"], weights=w) - float(tier["round_trip"])),
                }
            )
    out = pd.DataFrame(rows)
    if out.empty:
        return out
    return out.sort_values(["validation_net_edge_vs_round_trip"], ascending=False).reset_index(drop=True)


def _format_pct(x: float) -> str:
    return "n/a" if not np.isfinite(x) else f"{x:.2%}"


def _format_num(x: float) -> str:
    return "n/a" if not np.isfinite(x) else f"{x:.3f}"


def _build_report(event_study: pd.DataFrame, summary: pd.DataFrame, stage0: pd.DataFrame, fee_sens: pd.DataFrame) -> str:
    if event_study.empty:
        return (
            "# Higher-timeframe BTC/USD opportunity audit\n\n"
            "## Question\nDoes BTC/USD become more tradeable on 15m, 30m, or 1h bars compared with 5m?\n\n"
            "No eligible event rows were produced from cached data.\n"
        )

    # Primary horizon comparison (1h,2h,4h,8h) on validation at current fee tier.
    primary = event_study[
        (event_study["window_kind"] == "validation")
        & (event_study["taker_fee"] == 0.0025)
        & (event_study["horizon_hours"].isin([1.0, 2.0, 4.0, 8.0]))
    ].copy()

    best_by_tf: list[dict[str, object]] = []
    for tf in ["5m", "15m", "30m", "1h"]:
        t = primary[primary["timeframe"] == tf].copy()
        if t.empty:
            continue
        t["rank_score"] = t["median_forward_return"].fillna(-1.0) * 0.7 + t["mfe_mae_ratio"].fillna(0.0) * 0.3
        b = t.sort_values("rank_score", ascending=False).iloc[0]
        cls = "not_viable"
        if not stage0.empty:
            m = (
                (stage0["timeframe"] == b["timeframe"])
                & (stage0["event_family"] == b["event_family"])
                & (stage0["event_type"] == b["event_type"])
                & (stage0["lookback"] == b["lookback"])
                & (stage0["horizon_bars"] == b["horizon_bars"])
            )
            if m.any():
                cls = str(stage0.loc[m, "classification"].iloc[0])
        best_by_tf.append(
            {
                "timeframe": tf,
                "event_family": b["event_family"],
                "event_type": b["event_type"],
                "best_horizon": float(b["horizon_hours"]),
                "median_forward_return": float(b["median_forward_return"]),
                "hit_075": float(b["hit_rate_above_0_75pct"]),
                "mfe_mae_ratio": float(b["mfe_mae_ratio"]),
                "classification": cls,
            }
        )

    stage0_sorted = stage0.copy()
    if not stage0_sorted.empty:
        stage0_sorted["rank"] = np.arange(1, len(stage0_sorted) + 1)

    top_candidates = stage0_sorted.head(10) if not stage0_sorted.empty else pd.DataFrame()

    # Validation stability table for top candidates.
    stability_rows: list[str] = []
    if not top_candidates.empty:
        for _, row in top_candidates.iterrows():
            cand = (
                (event_study["timeframe"] == row["timeframe"])
                & (event_study["event_family"] == row["event_family"])
                & (event_study["event_type"] == row["event_type"])
                & (event_study["lookback"] == row["lookback"])
                & (event_study["horizon_bars"] == row["horizon_bars"])
                & (event_study["taker_fee"] == 0.0025)
            )
            x = event_study.loc[cand]
            if x.empty:
                continue
            v24q2 = x.loc[x["window_label"] == "val_2024_q2", "mean_forward_return"]
            v24q4 = x.loc[x["window_label"] == "val_2024_q4", "mean_forward_return"]
            v25q2 = x.loc[x["window_label"] == "val_2025_q2", "mean_forward_return"]
            v25q4 = x.loc[x["window_label"] == "val_2025_q4", "mean_forward_return"]
            candidate_name = f"{row['timeframe']}:{row['event_type']}:{int(row['lookback'])}:{int(row['horizon_bars'])}"
            stability_rows.append(
                "| "
                f"{candidate_name} | {_format_pct(v24q2.iloc[0]) if len(v24q2) else 'n/a'} | "
                f"{_format_pct(v24q4.iloc[0]) if len(v24q4) else 'n/a'} | "
                f"{_format_pct(v25q2.iloc[0]) if len(v25q2) else 'n/a'} | "
                f"{_format_pct(v25q4.iloc[0]) if len(v25q4) else 'n/a'} | "
                f"{int(row['validation_passed_windows'])} |"
            )

    # Fee sensitivity table using current top candidates.
    fee_rows: list[str] = []
    if not top_candidates.empty:
        for _, row in top_candidates.head(6).iterrows():
            key_mask = (
                (fee_sens["timeframe"] == row["timeframe"])
                & (fee_sens["event_family"] == row["event_family"])
                & (fee_sens["event_type"] == row["event_type"])
                & (fee_sens["lookback"] == row["lookback"])
                & (fee_sens["horizon_bars"] == row["horizon_bars"])
            ) if not fee_sens.empty else pd.Series(False, index=[])
            chunk = fee_sens.loc[key_mask] if not fee_sens.empty else pd.DataFrame()

            def _tier(taker: float) -> str:
                if chunk.empty:
                    return "n/a"
                z = chunk.loc[chunk["taker_fee"] == taker, "validation_net_edge_vs_round_trip"]
                return _format_pct(float(z.iloc[0])) if len(z) else "n/a"

            fee_rows.append(
                "| "
                f"{row['timeframe']}:{row['event_type']}:{int(row['lookback'])}:{int(row['horizon_bars'])} | "
                f"{_tier(0.0025)} | {_tier(0.0020)} | {_tier(0.0015)} | {_tier(0.0010)} | "
                f"{row['classification']} |"
            )

    # Direct question answers.
    tf_cmp_map = {r["timeframe"]: r for r in best_by_tf}
    best_5m = tf_cmp_map.get("5m")
    better_tfs: list[str] = []
    if best_5m and np.isfinite(best_5m["median_forward_return"]):
        for tf in ("15m", "30m", "1h"):
            t = tf_cmp_map.get(tf)
            if t and np.isfinite(t["median_forward_return"]) and float(t["median_forward_return"]) > float(best_5m["median_forward_return"]):
                better_tfs.append(tf)

    breakouts = summary[summary["event_family"] == "breakout_local_high_continuation"].copy()
    reclaims = summary[summary["event_family"] == "local_low_reclaim"].copy()
    pullbacks = summary[summary["event_family"] == "trend_pullback"].copy()
    baseline = summary[summary["timeframe"] == "5m"].copy()
    high_tf = summary[summary["timeframe"].isin(["15m", "30m", "1h"])].copy()
    nextbar_strength = breakouts[breakouts["event_type"] == "next_bar_confirmed_high_breakout"]["validation_mean_return"].mean()
    breakout_strength = breakouts["validation_mean_return"].mean()
    reclaim_gain = reclaims["validation_mean_return"].mean() - baseline["validation_mean_return"].mean()
    pullback_gain = pullbacks["validation_mean_return"].mean() - baseline["validation_mean_return"].mean()

    best_mfe_mae = event_study[
        (event_study["window_kind"] == "validation")
        & (event_study["taker_fee"] == 0.0025)
        & (event_study["horizon_hours"].isin([1.0, 2.0, 4.0, 8.0]))
    ].sort_values("mfe_mae_ratio", ascending=False)
    best_horizon_text = "n/a"
    if not best_mfe_mae.empty:
        best_horizon_text = f"{float(best_mfe_mae.iloc[0]['horizon_hours']):.1f}h"

    current_viable_count = int((stage0["classification"] == "stage0_pass").sum()) if not stage0.empty else 0
    scale_only_count = int((stage0["classification"] == "scale_only_candidate").sum()) if not stage0.empty else 0

    lines: list[str] = [
        "# Higher-timeframe BTC/USD opportunity audit",
        "",
        "## Question",
        "Does BTC/USD become more tradeable on 15m, 30m, or 1h bars compared with 5m?",
        "",
        "## Method",
        "Data, resampling, windows, event families, horizons, fees, leakage controls.",
        "",
        "- Data source: cached BTC/USD 5m OHLCV only, merged/deduplicated across cache files.",
        "- Resampling for 15m/30m/1h uses closed bars with open=first, high=max, low=min, close=last, volume=sum.",
        "- Fast-regime-only framing: no HMM overlay used; fast regime labels come from 5m classifier and are carried forward.",
        "- Discovery uses development + validation windows; `dev_2026_recent` is diagnostic-only and excluded from Stage 0 promotion gates.",
        "- Holdout 2023 is not used for discovery/scoring.",
        "- Long-only forward returns with horizon-specific MFE/MAE and fee tier sensitivity at Alpaca taker tiers.",
        "",
        "## Outputs",
        "Files generated.",
        "",
        "- data/research/higher_timeframe/higher_timeframe_event_study.csv",
        "- data/research/higher_timeframe/higher_timeframe_event_summary.csv",
        "- data/research/higher_timeframe/higher_timeframe_fee_sensitivity.csv",
        "- data/research/higher_timeframe/higher_timeframe_regime_breakdown.json",
        "- data/research/higher_timeframe/higher_timeframe_stage0_scorecard.csv",
        "- data/research/higher_timeframe/higher_timeframe_report.md",
        "",
        "## Timeframe comparison",
        "| Timeframe | Best event family | Best horizon | Median return | Hit > 0.75% | MFE/MAE | Stage 0 classification |",
        "|---|---|---:|---:|---:|---:|---|",
    ]
    for r in best_by_tf:
        lines.append(
            "| "
            f"{r['timeframe']} | {r['event_family']} / {r['event_type']} | {r['best_horizon']:.1f}h | "
            f"{_format_pct(r['median_forward_return'])} | {_format_pct(r['hit_075'])} | {_format_num(r['mfe_mae_ratio'])} | "
            f"{r['classification']} |"
        )

    lines.extend(
        [
            "",
            "## Top Stage 0 candidates",
            "| Rank | Timeframe | Event | Lookback | Horizon | Sample | Median | P25 | Hit > 0.75% | MFE/MAE | Fee tier | Classification |",
            "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|---|",
        ]
    )
    if top_candidates.empty:
        lines.append("| - | - | - | - | - | - | - | - | - | - | - | not_viable |")
    else:
        for _, r in top_candidates.iterrows():
            lines.append(
                "| "
                f"{int(r['rank'])} | {r['timeframe']} | {r['event_family']} / {r['event_type']} | "
                f"{int(r['lookback'])} | {float(r['horizon_hours']):.1f}h | {int(r['dev_sample_count_pooled'])} | "
                f"{_format_pct(float(r['dev_median_forward_return']))} | {_format_pct(float(r['dev_p25_forward_return']))} | "
                f"{_format_pct(float(r['dev_hit_rate_above_0_75pct']))} | {_format_num(float(r['dev_mfe_mae_ratio']))} | "
                "0.25/0.20/0.15/0.10 | "
                f"{r['classification']} |"
            )

    lines.extend(
        [
            "",
            "## Validation window stability",
            "| Candidate | val_2024_q2 | val_2024_q4 | val_2025_q2 | val_2025_q4 | Passed windows |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    if stability_rows:
        lines.extend(stability_rows)
    else:
        lines.append("| n/a | n/a | n/a | n/a | n/a | 0 |")

    lines.extend(
        [
            "",
            "## Fee sensitivity",
            "| Candidate | 0.25% taker | 0.20% taker | 0.15% taker | 0.10% taker | Classification |",
            "|---|---:|---:|---:|---:|---|",
        ]
    )
    if fee_rows:
        lines.extend(fee_rows)
    else:
        lines.append("| n/a | n/a | n/a | n/a | n/a | not_viable |")

    lines.extend(
        [
            "",
            "## Main findings",
            "Concise interpretation.",
            "",
            f"- Timeframe lift vs 5m baseline: {'/'.join(better_tfs) if better_tfs else 'none clearly better on current validation evidence'}.",
            f"- Breakout family average validation return at higher TFs: {_format_pct(float(high_tf[high_tf['event_family'] == 'breakout_local_high_continuation']['validation_mean_return'].mean())) if not high_tf.empty else 'n/a'}.",
            f"- Next-bar-confirmed breakout relative strength: {_format_pct(float(nextbar_strength)) if np.isfinite(nextbar_strength) else 'n/a'} vs breakout-family average {_format_pct(float(breakout_strength)) if np.isfinite(breakout_strength) else 'n/a'}.",
            f"- Reclaim events improvement vs 5m baseline: {_format_pct(float(reclaim_gain)) if np.isfinite(reclaim_gain) else 'n/a'}.",
            f"- Pullback events improvement vs 5m baseline: {_format_pct(float(pullback_gain)) if np.isfinite(pullback_gain) else 'n/a'}.",
            f"- Best observed MFE/MAE among primary horizons (1h/2h/4h/8h): {best_horizon_text}.",
            "",
            "## Risks",
            "Data leakage, resampling artefacts, low sample size, fee sensitivity, window dependence.",
            "",
            "- Some event definitions are proxy research filters and may not map 1:1 to executable production entries.",
            "- Resampling reduces microstructure noise but can hide intrabar path effects relevant to stops and fills.",
            "- Sparse event combinations can appear strong in one window and decay in validation.",
            "- Fee viability is highly sensitive to round-trip assumptions and trade frequency.",
            "",
            "## Recommendation",
            "Should any higher-timeframe event become an implementation candidate?",
            "If yes, specify exact timeframe, event definition, lookback, confirmation, and horizon.",
            "",
        ]
    )

    if current_viable_count > 0:
        top = stage0[stage0["classification"] == "stage0_pass"].sort_values("dev_mean_forward_return", ascending=False).iloc[0]
        lines.extend(
            [
                f"- Yes: promote research candidate `{top['timeframe']}` / `{top['event_type']}` / lookback `{int(top['lookback'])}` / horizon `{float(top['horizon_hours']):.1f}h` to isolated implementation research module.",
                "- Keep production defaults unchanged; implement only as a standalone experiment module.",
            ]
        )
    elif scale_only_count > 0:
        top = stage0[stage0["classification"] == "scale_only_candidate"].sort_values(
            "dev_mean_forward_return", ascending=False
        ).iloc[0]
        lines.extend(
            [
                f"- Not at current 0.25% taker fees. Scale-only candidate: `{top['timeframe']}` / `{top['event_type']}` / lookback `{int(top['lookback'])}` / horizon `{float(top['horizon_hours']):.1f}h`.",
                "- Delay implementation until lower fee tier assumptions are realistically attainable.",
            ]
        )
    else:
        lines.append("- No higher-timeframe event currently meets Stage 0 promotion gates at required fee viability.")

    lines.extend(
        [
            "",
            "### Specific answers",
            f"- Is 15m, 30m, or 1h materially better than 5m? {'Partially (see timeframe table)' if better_tfs else 'No material and robust improvement yet.'}",
            f"- Which event family improves the most with higher timeframe? `{summary.sort_values('validation_mean_return', ascending=False).iloc[0]['event_family']}`."
            if not summary.empty
            else "- Which event family improves the most with higher timeframe? n/a.",
            f"- Does next-bar-confirmed breakout still look best? {'Yes' if np.isfinite(nextbar_strength) and np.isfinite(breakout_strength) and nextbar_strength >= breakout_strength else 'No'} based on validation mean return.",
            f"- Do reclaim or pullback events improve at higher timeframe? Reclaim: {_format_pct(float(reclaim_gain)) if np.isfinite(reclaim_gain) else 'n/a'}, Pullback: {_format_pct(float(pullback_gain)) if np.isfinite(pullback_gain) else 'n/a'}.",
            f"- Which horizon gives the best MFE/MAE? `{best_horizon_text}` in this study.",
            f"- Are any candidates viable at current 0.25% taker fees? {'Yes' if current_viable_count > 0 else 'No'}.",
            f"- Are any candidates scale-only viable at 0.15% or 0.10%? {'Yes' if scale_only_count > 0 else 'No'}",
            f"- Should we implement a higher-timeframe strategy module next? {'Only as isolated research candidate module (not production).' if (current_viable_count > 0 or scale_only_count > 0) else 'No, continue research before implementation.'}",
        ]
    )
    return "\n".join(lines).strip() + "\n"


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    bars5m = _load_cached_btcusd_5m()
    bars5m["fast_regime"] = _fast_regime_series(bars5m)

    all_rows: list[dict[str, object]] = []
    regime_dump: dict[str, dict[str, dict[str, dict[str, int]]]] = {}

    # Exclude holdout from discovery calculations by default.
    run_windows = [w for w in WINDOWS if w.kind != "holdout"]

    for tf, cfg in TIMEFRAME_CONFIG.items():
        tf_minutes = int(cfg["minutes"])
        horizons = [int(h) for h in cfg["horizons"]]
        tf_bars = _resample_from_5m(bars5m, tf)
        tf_bars = _add_forward_fields(tf_bars, horizons)
        masks = _build_event_masks(tf_bars, tf)

        for ev in masks:
            family = str(ev["family"])
            event_type = str(ev["event_type"])
            lookback = int(ev["lookback"])
            mask = ev["mask"].astype(bool)

            for window in run_windows:
                in_window = (tf_bars.index >= window.start) & (tf_bars.index <= window.end)
                m = mask & in_window
                if not bool(m.any()):
                    continue

                for h in horizons:
                    fr = tf_bars.loc[m, f"forward_return_{h}"].dropna()
                    if fr.empty:
                        continue
                    mfe = tf_bars.loc[fr.index, f"mfe_{h}"].dropna()
                    mae = tf_bars.loc[fr.index, f"mae_{h}"].dropna()
                    reg = tf_bars.loc[fr.index, "fast_regime"].fillna(FastRegimeName.NEUTRAL.value).astype(str)
                    base = _metric_base(fr=fr, mfe=mfe, mae=mae, regimes=reg)
                    horizon_hours = _horizon_hours(tf_minutes, h)
                    avg_winner = float(base["avg_winner"]) if np.isfinite(base["avg_winner"]) else np.nan
                    avg_loser = float(base["avg_loser"]) if np.isfinite(base["avg_loser"]) else np.nan

                    for tier in FEE_TIERS:
                        rt = float(tier["round_trip"])
                        edge = float(tier["edge_gate_1_5x"])
                        row = {
                            "timeframe": tf,
                            "bar_minutes": tf_minutes,
                            "event_family": family,
                            "event_type": event_type,
                            "lookback": lookback,
                            "horizon_bars": int(h),
                            "horizon_hours": float(horizon_hours),
                            "window_kind": window.kind,
                            "window_label": window.name,
                            "diagnostic_only": bool(window.diagnostic_only),
                            "taker_fee": float(tier["taker_fee"]),
                            "round_trip": rt,
                            "edge_gate_1_5x": edge,
                            **base,
                            "pct_events_above_round_trip": float((fr > rt).mean()),
                            "pct_events_above_edge_gate_1_5x": float((fr > edge).mean()),
                            "break_even_hit_rate": _break_even_hit_rate(avg_winner, avg_loser, rt),
                        }
                        all_rows.append(row)

                    key = f"{tf}|{family}|{event_type}|{lookback}|{h}|{window.kind}|{window.name}"
                    regime_dump[key] = json.loads(str(base["regime_breakdown"]))

    event_study = pd.DataFrame(all_rows)
    if event_study.empty:
        event_study.to_csv(OUTPUT_EVENT_STUDY, index=False)
        pd.DataFrame().to_csv(OUTPUT_EVENT_SUMMARY, index=False)
        pd.DataFrame().to_csv(OUTPUT_FEE_SENSITIVITY, index=False)
        pd.DataFrame().to_csv(OUTPUT_STAGE0, index=False)
        OUTPUT_REGIME_BREAKDOWN.write_text("{}", encoding="utf-8")
        OUTPUT_REPORT.write_text(_build_report(event_study, pd.DataFrame(), pd.DataFrame(), pd.DataFrame()), encoding="utf-8")
        return

    event_summary = _summarize_event_rows(event_study)
    stage0 = _stage0_scorecard(event_study)
    fee_sens = _fee_sensitivity(stage0, event_study)

    # Holdout is only computed and appended for strict stage0_pass candidates.
    if not stage0.empty and (stage0["classification"] == "stage0_pass").any():
        holdout_rows: list[dict[str, object]] = []
        holdout_windows = [w for w in WINDOWS if w.kind == "holdout"]
        for tf, cfg in TIMEFRAME_CONFIG.items():
            tf_minutes = int(cfg["minutes"])
            horizons = [int(h) for h in cfg["horizons"]]
            tf_bars = _resample_from_5m(bars5m, tf)
            tf_bars = _add_forward_fields(tf_bars, horizons)
            masks = _build_event_masks(tf_bars, tf)
            pass_cands = stage0[(stage0["classification"] == "stage0_pass") & (stage0["timeframe"] == tf)]
            if pass_cands.empty:
                continue
            for _, cand in pass_cands.iterrows():
                ev = next(
                    (
                        m
                        for m in masks
                        if str(m["family"]) == str(cand["event_family"])
                        and str(m["event_type"]) == str(cand["event_type"])
                        and int(m["lookback"]) == int(cand["lookback"])
                    ),
                    None,
                )
                if ev is None:
                    continue
                mask = ev["mask"].astype(bool)
                h = int(cand["horizon_bars"])
                for window in holdout_windows:
                    in_window = (tf_bars.index >= window.start) & (tf_bars.index <= window.end)
                    m = mask & in_window
                    fr = tf_bars.loc[m, f"forward_return_{h}"].dropna()
                    if fr.empty:
                        continue
                    mfe = tf_bars.loc[fr.index, f"mfe_{h}"].dropna()
                    mae = tf_bars.loc[fr.index, f"mae_{h}"].dropna()
                    reg = tf_bars.loc[fr.index, "fast_regime"].fillna(FastRegimeName.NEUTRAL.value).astype(str)
                    base = _metric_base(fr=fr, mfe=mfe, mae=mae, regimes=reg)
                    for tier in FEE_TIERS:
                        rt = float(tier["round_trip"])
                        edge = float(tier["edge_gate_1_5x"])
                        holdout_rows.append(
                            {
                                "timeframe": tf,
                                "bar_minutes": tf_minutes,
                                "event_family": str(cand["event_family"]),
                                "event_type": str(cand["event_type"]),
                                "lookback": int(cand["lookback"]),
                                "horizon_bars": h,
                                "horizon_hours": _horizon_hours(tf_minutes, h),
                                "window_kind": window.kind,
                                "window_label": window.name,
                                "diagnostic_only": bool(window.diagnostic_only),
                                "taker_fee": float(tier["taker_fee"]),
                                "round_trip": rt,
                                "edge_gate_1_5x": edge,
                                **base,
                                "pct_events_above_round_trip": float((fr > rt).mean()),
                                "pct_events_above_edge_gate_1_5x": float((fr > edge).mean()),
                                "break_even_hit_rate": _break_even_hit_rate(
                                    float(base["avg_winner"]) if np.isfinite(base["avg_winner"]) else np.nan,
                                    float(base["avg_loser"]) if np.isfinite(base["avg_loser"]) else np.nan,
                                    rt,
                                ),
                            }
                        )
        if holdout_rows:
            event_study = pd.concat([event_study, pd.DataFrame(holdout_rows)], ignore_index=True)

    event_study.to_csv(OUTPUT_EVENT_STUDY, index=False)
    event_summary.to_csv(OUTPUT_EVENT_SUMMARY, index=False)
    fee_sens.to_csv(OUTPUT_FEE_SENSITIVITY, index=False)
    stage0.to_csv(OUTPUT_STAGE0, index=False)
    OUTPUT_REGIME_BREAKDOWN.write_text(json.dumps(regime_dump, indent=2, sort_keys=True), encoding="utf-8")
    OUTPUT_REPORT.write_text(_build_report(event_study, event_summary, stage0, fee_sens), encoding="utf-8")


if __name__ == "__main__":
    main()
