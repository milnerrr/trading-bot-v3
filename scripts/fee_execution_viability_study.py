#!/usr/bin/env python3
"""Fee and execution viability study for BTC/USD intraday candidate families.

Research-only script:
- deterministic event definitions (no parameter tuning loop)
- no production default changes
- no RiskManager changes
- no live-trading behavior changes
- no HMM overlay
- writes outputs only under data/research/
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import pandas as pd

from core.fast_regime import FastRegimeClassifier, FastRegimeName
from core.intraday_strategies.indicators import adx as calc_adx
from core.intraday_strategies.indicators import atr as calc_atr
from core.intraday_strategies.indicators import bollinger_bands
from core.intraday_strategies.indicators import ema as calc_ema
from core.intraday_strategies.indicators import keltner_channel
from core.intraday_strategies.indicators import rolling_vwap_24h


HORIZONS: tuple[int, ...] = (3, 6, 12, 24, 48)
FAMILY_ORDER: tuple[str, ...] = (
    "breakout",
    "local_low_reclaim",
    "vwap_reclaim",
    "trend_pullback",
    "ema_momentum",
    "bb_squeeze",
    "donchian_breakout",
)

DEVELOPMENT_WINDOWS: tuple[tuple[str, str, str], ...] = (
    ("2024 Q1", "2024-01-01", "2024-03-31 23:59:59"),
    ("2024 Q3", "2024-07-01", "2024-09-30 23:59:59"),
    ("2025 Q1", "2025-01-01", "2025-03-31 23:59:59"),
    ("2026-02-18 to 2026-05-18", "2026-02-18", "2026-05-18 23:59:59"),
)
VALIDATION_WINDOWS: tuple[tuple[str, str, str], ...] = (
    ("2024 Q2", "2024-04-01", "2024-06-30 23:59:59"),
    ("2024 Q4", "2024-10-01", "2024-12-31 23:59:59"),
    ("2025 Q2", "2025-04-01", "2025-06-30 23:59:59"),
    ("2025 Q4", "2025-10-01", "2025-12-31 23:59:59"),
)

FEE_TIERS: tuple[dict[str, float], ...] = (
    {"taker_fee": 0.0025, "round_trip": 0.0050, "edge_gate_1_5x": 0.0075},
    {"taker_fee": 0.0020, "round_trip": 0.0040, "edge_gate_1_5x": 0.0060},
    {"taker_fee": 0.0015, "round_trip": 0.0030, "edge_gate_1_5x": 0.0045},
    {"taker_fee": 0.0010, "round_trip": 0.0020, "edge_gate_1_5x": 0.0030},
)

# Alpaca 30D crypto volume breakpoints matching user-requested taker tiers.
ALPACA_VOLUME_TARGETS: dict[float, float] = {
    0.0020: 500_000.0,
    0.0015: 10_000_000.0,
    0.0010: 100_000_000.0,
}

OUTPUT_DIR = Path("data/research")
OUTPUT_SUMMARY = OUTPUT_DIR / "fee_viability_summary.csv"
OUTPUT_HIT_RATES = OUTPUT_DIR / "fee_threshold_hit_rates.csv"
OUTPUT_REPORT = OUTPUT_DIR / "fee_viability_report.md"


@dataclass(frozen=True)
class WindowSpec:
    window_set: str
    label: str
    start: pd.Timestamp
    end: pd.Timestamp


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
        raise FileNotFoundError(
            "No cached BTC/USD 5m data found. Expected files matching *BTC_USD*5Min* in backtest cache paths."
        )
    out = pd.concat(frames).sort_index()
    out = out[~out.index.duplicated(keep="last")]
    for col in ("open", "high", "low", "close", "volume"):
        if col not in out.columns:
            raise ValueError(f"Required OHLCV column missing from cache: {col}")
    out[["open", "high", "low", "close", "volume"]] = out[["open", "high", "low", "close", "volume"]].astype(float)
    return out.dropna(subset=["open", "high", "low", "close", "volume"])


def _build_windows() -> list[WindowSpec]:
    windows: list[WindowSpec] = []
    for label, start_s, end_s in DEVELOPMENT_WINDOWS:
        windows.append(
            WindowSpec(
                window_set="development",
                label=label,
                start=pd.Timestamp(start_s, tz="UTC"),
                end=pd.Timestamp(end_s, tz="UTC"),
            )
        )
    for label, start_s, end_s in VALIDATION_WINDOWS:
        windows.append(
            WindowSpec(
                window_set="validation",
                label=label,
                start=pd.Timestamp(start_s, tz="UTC"),
                end=pd.Timestamp(end_s, tz="UTC"),
            )
        )
    return windows


def _fast_regime_series(df: pd.DataFrame) -> pd.Series:
    if "fast_regime" in df.columns and df["fast_regime"].notna().any():
        return df["fast_regime"].astype(str).fillna("Unknown")
    cfg = FastRegimeClassifier().cfg
    high = df["high"].astype(float)
    low = df["low"].astype(float)
    close = df["close"].astype(float)
    adx = calc_adx(high, low, close, 14)
    atr = calc_atr(high, low, close, 14)
    atr_mean = atr.rolling(20, min_periods=20).mean()
    vwap = rolling_vwap_24h(df)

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


def _add_forward_fields(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    close = out["close"]
    high = out["high"]
    low = out["low"]
    for h in HORIZONS:
        out[f"forward_return_{h}"] = close.shift(-h) / close - 1.0
        out[f"mfe_{h}"] = high.shift(-1).rolling(h, min_periods=h).max().shift(-(h - 1)) / close - 1.0
        out[f"mae_{h}"] = low.shift(-1).rolling(h, min_periods=h).min().shift(-(h - 1)) / close - 1.0
    return out


def _event_masks(base: pd.DataFrame) -> dict[str, pd.Series]:
    close = base["close"]
    high = base["high"]
    low = base["low"]
    vol = base["volume"]

    ema9 = calc_ema(close, 9)
    ema21 = calc_ema(close, 21)
    ema50 = calc_ema(close, 50)
    adx14 = calc_adx(high, low, close, 14)
    atr14 = calc_atr(high, low, close, 14)
    vwap = rolling_vwap_24h(base)
    bb = bollinger_bands(close, 20, 2.0)
    kc = keltner_channel(high, low, close, ema_window=20, atr_window=20, atr_multiple=1.5)

    prior_high_24 = high.shift(1).rolling(24, min_periods=24).max()
    prior_low_24 = low.shift(1).rolling(24, min_periods=24).min()
    prior_high_20 = high.shift(1).rolling(20, min_periods=20).max()

    cross_ema_up = (ema9.shift(1) <= ema21.shift(1)) & (ema9 > ema21)
    vol_avg5 = vol.shift(1).rolling(5, min_periods=5).mean()

    prev_made_local_low = low.shift(1) <= prior_low_24.shift(1)
    local_low_reclaim = prev_made_local_low & (close > high.shift(1)) & (close > ema21)

    vwap_reclaim = (close.shift(1) <= vwap.shift(1)) & (close > vwap)

    trend_pullback = (close > ema50) & (adx14 > 25.0) & (low <= ema21) & (close > ema21) & (close > close.shift(1))

    squeeze_on = (bb["bb_upper"] < kc["kc_upper"]) & (bb["bb_lower"] > kc["kc_lower"])
    squeeze_release = squeeze_on.shift(1).fillna(False) & (~squeeze_on.fillna(False))
    bb_squeeze = squeeze_release & (close > bb["bb_upper"])

    breakout = close > prior_high_24
    donchian = close > prior_high_20
    ema_momo = cross_ema_up & (close > ema50) & (adx14 > 25.0) & (vol > 1.5 * vol_avg5)

    return {
        "breakout": breakout.fillna(False),
        "local_low_reclaim": local_low_reclaim.fillna(False),
        "vwap_reclaim": vwap_reclaim.fillna(False),
        "trend_pullback": trend_pullback.fillna(False),
        "ema_momentum": ema_momo.fillna(False),
        "bb_squeeze": bb_squeeze.fillna(False),
        "donchian_breakout": donchian.fillna(False),
    }


def _compute_events(df: pd.DataFrame, windows: Sequence[WindowSpec]) -> pd.DataFrame:
    base = _add_forward_fields(df.copy())
    base["fast_regime"] = _fast_regime_series(base)
    masks = _event_masks(base)

    rows: list[pd.DataFrame] = []
    cols = ["close", "high", "low", "volume", "fast_regime"] + [f"forward_return_{h}" for h in HORIZONS]
    cols += [f"mfe_{h}" for h in HORIZONS] + [f"mae_{h}" for h in HORIZONS]
    for window in windows:
        in_window = (base.index >= window.start) & (base.index <= window.end)
        for family, mask in masks.items():
            m = in_window & mask
            if not m.any():
                continue
            tmp = base.loc[m, cols].copy()
            tmp["timestamp"] = tmp.index
            tmp["family"] = family
            tmp["window_set"] = window.window_set
            tmp["window_label"] = window.label
            rows.append(tmp.reset_index(drop=True))
    if not rows:
        return pd.DataFrame()
    out = pd.concat(rows, ignore_index=True)
    return out.sort_values(["timestamp", "family"]).reset_index(drop=True)


def _regime_breakdown(values: Iterable[str]) -> str:
    counts = pd.Series(list(values)).value_counts(dropna=False).sort_index()
    return json.dumps({str(k): int(v) for k, v in counts.items()}, sort_keys=True)


def _metrics(events: pd.DataFrame, horizon: int) -> dict[str, float | int | str]:
    fr = events[f"forward_return_{horizon}"].dropna()
    mfe = events[f"mfe_{horizon}"].dropna()
    mae = events[f"mae_{horizon}"].dropna()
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
            "max_favourable_excursion": np.nan,
            "max_adverse_excursion": np.nan,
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
    mean_abs_mae = float(np.abs(mae.mean())) if len(mae) else np.nan
    mfe_mae_ratio = mean_mfe / mean_abs_mae if np.isfinite(mean_mfe) and np.isfinite(mean_abs_mae) and mean_abs_mae > 0 else np.nan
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
        "max_favourable_excursion": float(mfe.max()),
        "max_adverse_excursion": float(mae.min()),
        "mfe_mae_ratio": float(mfe_mae_ratio) if np.isfinite(mfe_mae_ratio) else np.nan,
        "avg_winner": avg_winner,
        "avg_loser": avg_loser,
        "regime_breakdown": _regime_breakdown(events["fast_regime"]),
    }


def _break_even_hit_rate(avg_winner: float, avg_loser: float, round_trip_fee: float) -> float:
    if not (np.isfinite(avg_winner) and np.isfinite(avg_loser)):
        return np.nan
    if avg_winner <= 0.0 or avg_loser >= 0.0:
        return np.nan
    denom = avg_winner - avg_loser
    if denom <= 0.0:
        return np.nan
    return float((round_trip_fee - avg_loser) / denom)


def _validation_days() -> int:
    total = 0
    for _, start_s, end_s in VALIDATION_WINDOWS:
        s = pd.Timestamp(start_s, tz="UTC")
        e = pd.Timestamp(end_s, tz="UTC")
        total += int((e.normalize() - s.normalize()).days + 1)
    return total


def _summary_and_hit_rates(events: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    if events.empty:
        return pd.DataFrame(), pd.DataFrame()

    metric_rows: list[dict[str, object]] = []
    for (family, window_set), grp in events.groupby(["family", "window_set"], sort=False):
        for h in HORIZONS:
            row: dict[str, object] = {"family": family, "window_set": window_set, "horizon_bars": h}
            row.update(_metrics(grp, h))
            metric_rows.append(row)
    metric_df = pd.DataFrame(metric_rows)

    # Detailed threshold hit rates across tiers/horizons/windows.
    hit_rows: list[dict[str, object]] = []
    for _, base_row in metric_df.iterrows():
        family = str(base_row["family"])
        window_set = str(base_row["window_set"])
        h = int(base_row["horizon_bars"])
        filtered = events[(events["family"] == family) & (events["window_set"] == window_set)]
        fr = filtered[f"forward_return_{h}"].dropna()
        for tier in FEE_TIERS:
            rt = float(tier["round_trip"])
            edge15 = float(tier["edge_gate_1_5x"])
            hit_rows.append(
                {
                    "family": family,
                    "window_set": window_set,
                    "horizon_bars": h,
                    "taker_fee": float(tier["taker_fee"]),
                    "round_trip": rt,
                    "edge_gate_1_5x": edge15,
                    "sample_count": int(base_row["sample_count"]),
                    "mean_forward_return": float(base_row["mean_forward_return"]) if pd.notna(base_row["mean_forward_return"]) else np.nan,
                    "median_forward_return": float(base_row["median_forward_return"]) if pd.notna(base_row["median_forward_return"]) else np.nan,
                    "pct_events_above_round_trip": float((fr > rt).mean()) if len(fr) else np.nan,
                    "pct_events_above_edge_gate_1_5x": float((fr > edge15).mean()) if len(fr) else np.nan,
                    "expected_fee_drag_round_trip": rt,
                    "expected_net_edge_after_round_trip": float(fr.mean() - rt) if len(fr) else np.nan,
                    "break_even_hit_rate": _break_even_hit_rate(
                        float(base_row["avg_winner"]) if pd.notna(base_row["avg_winner"]) else np.nan,
                        float(base_row["avg_loser"]) if pd.notna(base_row["avg_loser"]) else np.nan,
                        rt,
                    ),
                    "hit_rate_positive": float(base_row["hit_rate_positive"]) if pd.notna(base_row["hit_rate_positive"]) else np.nan,
                    "avg_winner": float(base_row["avg_winner"]) if pd.notna(base_row["avg_winner"]) else np.nan,
                    "avg_loser": float(base_row["avg_loser"]) if pd.notna(base_row["avg_loser"]) else np.nan,
                    "regime_breakdown": str(base_row["regime_breakdown"]),
                }
            )
    hit_rates = pd.DataFrame(hit_rows)

    # Summary table (validation-only, 12-bar horizon) for viability call.
    primary = hit_rates[(hit_rates["window_set"] == "validation") & (hit_rates["horizon_bars"] == 12)].copy()
    validation_days = float(_validation_days())
    summary_rows: list[dict[str, object]] = []

    for family in FAMILY_ORDER:
        fam = primary[primary["family"] == family].copy()
        if fam.empty:
            for tier in FEE_TIERS:
                summary_rows.append(
                    {
                        "family": family,
                        "taker_fee": float(tier["taker_fee"]),
                        "round_trip": float(tier["round_trip"]),
                        "edge_gate_1_5x": float(tier["edge_gate_1_5x"]),
                        "sample_count": 0,
                        "mean_forward_return": np.nan,
                        "hit_rate_positive": np.nan,
                        "pct_events_above_round_trip": np.nan,
                        "pct_events_above_edge_gate_1_5x": np.nan,
                        "expected_fee_drag_round_trip": float(tier["round_trip"]),
                        "expected_net_edge_after_round_trip": np.nan,
                        "avg_winner": np.nan,
                        "avg_loser": np.nan,
                        "break_even_hit_rate": np.nan,
                        "is_viable_at_tier": False,
                        "viability_label": "insufficient_evidence",
                        "validation_events_per_day": np.nan,
                        "required_avg_notional_to_reach_tier_30d": np.nan,
                        "required_round_trips_at_2000usd_30d": np.nan,
                    }
                )
            continue

        sample_count = int(fam["sample_count"].iloc[0])
        events_per_day = sample_count / validation_days if validation_days > 0 else np.nan

        tier_viability: dict[float, bool] = {}
        for tier in FEE_TIERS:
            taker = float(tier["taker_fee"])
            one = fam[fam["taker_fee"] == taker].iloc[0]
            observed = float(one["hit_rate_positive"]) if pd.notna(one["hit_rate_positive"]) else np.nan
            breakeven = float(one["break_even_hit_rate"]) if pd.notna(one["break_even_hit_rate"]) else np.nan
            expected_net = float(one["expected_net_edge_after_round_trip"]) if pd.notna(one["expected_net_edge_after_round_trip"]) else np.nan
            is_viable = bool(
                np.isfinite(expected_net)
                and expected_net > 0.0
                and np.isfinite(observed)
                and np.isfinite(breakeven)
                and (0.0 <= breakeven <= 1.0)
                and observed >= breakeven
            )
            tier_viability[taker] = is_viable

        if tier_viability.get(0.0025, False):
            label = "viable_current"
        elif any(tier_viability.get(t, False) for t in (0.0020, 0.0015, 0.0010)):
            label = "scale_viable"
        else:
            label = "not_viable"

        for tier in FEE_TIERS:
            taker = float(tier["taker_fee"])
            one = fam[fam["taker_fee"] == taker].iloc[0]
            volume_target = ALPACA_VOLUME_TARGETS.get(taker, np.nan)
            if np.isfinite(volume_target) and np.isfinite(events_per_day) and events_per_day > 0:
                required_notional = float(volume_target / (events_per_day * 30.0 * 2.0))
            else:
                required_notional = np.nan
            required_round_trips_2k = float(volume_target / (2.0 * 2000.0)) if np.isfinite(volume_target) else np.nan

            summary_rows.append(
                {
                    "family": family,
                    "taker_fee": taker,
                    "round_trip": float(tier["round_trip"]),
                    "edge_gate_1_5x": float(tier["edge_gate_1_5x"]),
                    "sample_count": sample_count,
                    "mean_forward_return": float(one["mean_forward_return"]) if pd.notna(one["mean_forward_return"]) else np.nan,
                    "hit_rate_positive": float(one["hit_rate_positive"]) if pd.notna(one["hit_rate_positive"]) else np.nan,
                    "pct_events_above_round_trip": float(one["pct_events_above_round_trip"])
                    if pd.notna(one["pct_events_above_round_trip"])
                    else np.nan,
                    "pct_events_above_edge_gate_1_5x": float(one["pct_events_above_edge_gate_1_5x"])
                    if pd.notna(one["pct_events_above_edge_gate_1_5x"])
                    else np.nan,
                    "expected_fee_drag_round_trip": float(one["expected_fee_drag_round_trip"])
                    if pd.notna(one["expected_fee_drag_round_trip"])
                    else np.nan,
                    "expected_net_edge_after_round_trip": float(one["expected_net_edge_after_round_trip"])
                    if pd.notna(one["expected_net_edge_after_round_trip"])
                    else np.nan,
                    "avg_winner": float(one["avg_winner"]) if pd.notna(one["avg_winner"]) else np.nan,
                    "avg_loser": float(one["avg_loser"]) if pd.notna(one["avg_loser"]) else np.nan,
                    "break_even_hit_rate": float(one["break_even_hit_rate"]) if pd.notna(one["break_even_hit_rate"]) else np.nan,
                    "is_viable_at_tier": bool(tier_viability.get(taker, False)),
                    "viability_label": label,
                    "validation_events_per_day": float(events_per_day) if np.isfinite(events_per_day) else np.nan,
                    "required_avg_notional_to_reach_tier_30d": required_notional,
                    "required_round_trips_at_2000usd_30d": required_round_trips_2k,
                }
            )

    summary = pd.DataFrame(summary_rows)
    return summary, hit_rates


def _report(summary: pd.DataFrame, hit_rates: pd.DataFrame) -> str:
    if summary.empty:
        return (
            "# Research report: Fee and execution viability study\n\n"
            "## Question\nWhat behaviour was tested?\n\n"
            "No eligible BTC/USD event rows were found in the requested windows.\n\n"
            "## Method\nData used, windows, events, horizons, filters.\n\n"
            "- Cached BTC/USD 5m data lookup failed to produce event samples.\n\n"
            "## Outputs\nFiles generated.\n\n"
            "- data/research/fee_viability_summary.csv\n"
            "- data/research/fee_threshold_hit_rates.csv\n"
            "- data/research/fee_viability_report.md\n\n"
            "## Main findings\nConcise interpretation.\n\n"
            "No findings due to zero sample.\n\n"
            "## Tables\nTop event types by forward expectancy, hit rate, sample size.\n\n"
            "No table generated.\n\n"
            "## Risks\nData leakage, low sample size, fee sensitivity, window dependence.\n\n"
            "- Missing event sample coverage.\n\n"
            "## Recommendation\nShould this become a strategy candidate? If yes, what exact entry candidate should be implemented next?\n\n"
            "No strategy candidate recommendation until sample coverage exists.\n"
        )

    current = summary[summary["taker_fee"] == 0.0025].copy()
    current = current.sort_values(["expected_net_edge_after_round_trip", "pct_events_above_edge_gate_1_5x"], ascending=False)
    top_rows = current.head(5)

    viable_current = current[current["viability_label"] == "viable_current"]["family"].tolist()
    scale_viable = current[current["viability_label"] == "scale_viable"]["family"].tolist()
    not_viable = current[current["viability_label"] == "not_viable"]["family"].tolist()
    insufficient = current[current["viability_label"] == "insufficient_evidence"]["family"].tolist()

    def _fmt_list(values: list[str]) -> str:
        return ", ".join(f"`{v}`" for v in values) if values else "none"

    table_lines = [
        "| family | sample_count | mean_forward_return(12b val) | hit_rate_positive | pct>0.50% | pct>0.75% |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for _, row in top_rows.iterrows():
        table_lines.append(
            "| "
            f"{row['family']} | {int(row['sample_count'])} | {row['mean_forward_return']:.4%} | "
            f"{row['hit_rate_positive']:.1%} | {row['pct_events_above_round_trip']:.1%} | "
            f"{row['pct_events_above_edge_gate_1_5x']:.1%} |"
        )

    # 0.20 / 0.15 / 0.10 notional requirements (for strategy families with evidence).
    notional_lines: list[str] = []
    for fee in (0.0020, 0.0015, 0.0010):
        chunk = summary[summary["taker_fee"] == fee].copy()
        chunk = chunk[chunk["sample_count"] > 0]
        if chunk.empty:
            continue
        chunk = chunk.sort_values("required_avg_notional_to_reach_tier_30d")
        best = chunk.iloc[0]
        notional_lines.append(
            f"- To target taker `{fee:.2%}`, lowest implied average round-trip notional is "
            f"`{best['required_avg_notional_to_reach_tier_30d']:.2f} USD` per event cadence "
            f"(family `{best['family']}`); at 2,000 USD round-trips this tier needs "
            f"`{best['required_round_trips_at_2000usd_30d']:.0f}` round-trips in 30 days."
        )

    text = [
        "# Research report: Fee and execution viability study",
        "",
        "## Question",
        "What behaviour was tested?",
        "",
        "BTC/USD 5-minute event families were tested for forward-return durability against four taker-fee tiers, "
        "focusing on execution viability rather than strategy optimization.",
        "",
        "## Method",
        "Data used, windows, events, horizons, filters.",
        "",
        "- Data: cached BTC/USD 5m OHLCV from existing backtest cache locations with existing fast-regime labels where available.",
        "- Development windows: 2024 Q1, 2024 Q3, 2025 Q1, 2026-02-18 to 2026-05-18.",
        "- Validation windows: 2024 Q2, 2024 Q4, 2025 Q2, 2025 Q4.",
        "- Families: breakout, local low reclaim, VWAP reclaim, trend pullback, EMA momentum, BB squeeze, Donchian breakout.",
        "- Horizons: 3, 6, 12, 24, 48 bars (15m, 30m, 1h, 2h, 4h).",
        "- Fees tested: taker 0.25/0.20/0.15/0.10 with round-trip and 1.5x edge gates as requested.",
        "",
        "## Outputs",
        "Files generated.",
        "",
        "- data/research/fee_viability_summary.csv",
        "- data/research/fee_threshold_hit_rates.csv",
        "- data/research/fee_viability_report.md",
        "",
        "## Main findings",
        "Concise interpretation.",
        "",
        f"- Viable at current 0.25% taker fees: {_fmt_list(viable_current)}.",
        f"- Scale-viable (not current, but viable at lower fee tier): {_fmt_list(scale_viable)}.",
        f"- Not viable even at tested lower tiers: {_fmt_list(not_viable)}.",
        f"- Insufficient evidence in current cached windows: {_fmt_list(insufficient)}.",
        "",
        "## Tables",
        "Top event types by forward expectancy, hit rate, sample size.",
        "",
        *table_lines,
        "",
        "## Risks",
        "Data leakage, low sample size, fee sensitivity, window dependence.",
        "",
        "- Event labels are deterministic research proxies, not executable order logic; live fills and slippage can degrade edges.",
        "- Several families can have sparse event counts in validation windows, increasing ranking instability.",
        "- Fee sensitivity is high: many families lose viability when moving from 0.10%-0.15% back to 0.25% taker.",
        "- 2026-02-18 to 2026-05-18 was used only as development context and is not treated as clean holdout.",
        "",
        "## Recommendation",
        "Should this become a strategy candidate? If yes, what exact entry candidate should be implemented next?",
        "",
    ]

    if viable_current:
        text.append(
            "Yes, as a strategy candidate shortlist only for families with current-fee viability confirmed on validation windows."
        )
        text.append(
            "Next exact entry candidate to implement in isolated backtest research: the highest-ranked `viable_current` family "
            "at horizon 12 bars with fixed, non-optimized thresholds from this report."
        )
    elif scale_viable:
        text.append(
            "Not yet at current fee tier; treat as scale-viable research candidates pending materially lower fee tier attainment."
        )
        text.append(
            "Next exact entry candidate to implement: highest-ranked `scale_viable` family under the 0.15% taker tier "
            "for a validation-only execution replay."
        )
    else:
        text.append("No strategy candidate recommendation at current evidence quality and fee assumptions.")

    if notional_lines:
        text.extend(["", "Additional tier-reaching implications:"])
        text.extend(notional_lines)

    return "\n".join(text).strip() + "\n"


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    bars = _load_cached_btcusd_5m()
    windows = _build_windows()
    events = _compute_events(bars, windows)
    summary, hit_rates = _summary_and_hit_rates(events)
    summary.to_csv(OUTPUT_SUMMARY, index=False)
    hit_rates.to_csv(OUTPUT_HIT_RATES, index=False)
    OUTPUT_REPORT.write_text(_report(summary, hit_rates), encoding="utf-8")


if __name__ == "__main__":
    main()
