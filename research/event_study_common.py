"""Shared utilities for intraday event studies on BTC/USD 5m bars."""

from __future__ import annotations

import logging
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

import json

from core.fast_regime import FastRegimeConfig, FastRegimeName
from core.intraday_strategies.indicators import (
    adx as calc_adx,
    atr as calc_atr,
    bollinger_bands,
    col,
    ema,
    rolling_vwap_24h,
    rsi as calc_rsi,
    z_score,
)

logger = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RESEARCH_DIR = REPO_ROOT / "data" / "research"
BTC_CACHE_PATH = DEFAULT_RESEARCH_DIR / "cache" / "btc_usd_5m.parquet"
FAST_REGIME_CACHE_PATH = DEFAULT_RESEARCH_DIR / "cache" / "btc_usd_5m_fast_regime.parquet"

FORWARD_HORIZONS: Tuple[int, ...] = (3, 6, 12, 24, 48)
# Gross return hurdles matching 0.30% / 0.45% / 0.60% / 0.75% edge gates.
FEE_HIT_THRESHOLDS: Tuple[Tuple[str, float], ...] = (
    ("0_30pct", 0.0030),
    ("0_45pct", 0.0045),
    ("0_60pct", 0.0060),
    ("0_75pct", 0.0075),
)

WARMUP_BARS = 320


def ensure_research_dir(path: Optional[Path] = None) -> Path:
    out = path or DEFAULT_RESEARCH_DIR
    out.mkdir(parents=True, exist_ok=True)
    return out


def load_btc_5m_bars(
    start: datetime,
    end: datetime,
    *,
    bars_path: Optional[str] = None,
    minutes: int = 5,
) -> pd.DataFrame:
    """Load 5m BTC/USD OHLCV from parquet/csv or Alpaca via backtester."""
    if bars_path:
        p = Path(bars_path)
        if not p.exists():
            raise FileNotFoundError(f"bars_path not found: {p}")
        if p.suffix.lower() == ".parquet":
            df = pd.read_parquet(p)
        else:
            df = pd.read_csv(p)
        if "timestamp" in df.columns:
            df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
            df = df.set_index("timestamp")
        df.index = pd.DatetimeIndex(df.index).tz_convert("UTC")
        cols = ["open", "high", "low", "close", "volume"]
        return df[cols].astype(float).sort_index()

    os.environ.setdefault("ASSET_MARKET", "crypto")
    import config  # noqa: WPS433

    config._apply_crypto_preset()  # type: ignore[attr-defined]
    from backtest.backtester import AllocationBacktester  # noqa: WPS433

    bt = AllocationBacktester(initial_capital=10_000.0)
    return bt.fetch_intraday_bars("BTC/USD", start, end, minutes=minutes)


def precompute_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add causal indicator columns used by breakout and reclaim studies."""
    out = df.copy()
    high = col(out, "high")
    low = col(out, "low")
    close = col(out, "close")
    volume = col(out, "volume")
    open_ = col(out, "open")

    out["vwap_24h"] = rolling_vwap_24h(out)
    out["ema9"] = ema(close, 9)
    out["ema21"] = ema(close, 21)
    out["ema50"] = ema(close, 50)
    out["atr14"] = calc_atr(high, low, close, 14)
    out["atr_mean20"] = out["atr14"].rolling(20, min_periods=20).mean()
    out["adx14"] = calc_adx(high, low, close, 14)
    out["rsi14"] = calc_rsi(close, 14)
    bb = bollinger_bands(close, 20, 2.0)
    out["bb_upper"] = bb["bb_upper"]
    out["bb_middle"] = bb["bb_middle"]
    out["bb_lower"] = bb["bb_lower"]
    out["vol_median20"] = volume.rolling(20, min_periods=20).median()
    out["vol_pct_rank100"] = volume.rolling(100, min_periods=50).apply(
        lambda s: float(pd.Series(s).rank(pct=True).iloc[-1]),
        raw=False,
    )
    out["z_close20"] = z_score(close, 20)
    out["vwap_z"] = (close - out["vwap_24h"]) / close.rolling(20, min_periods=20).std(ddof=0).replace(0, np.nan)
    out["prior_high"] = high.shift(1)
    out["range_width_pct"] = (high.rolling(24, min_periods=12).max() - low.rolling(24, min_periods=12).min()) / close
    out["range_width_pct_rank"] = out["range_width_pct"].rolling(96, min_periods=48).apply(
        lambda s: float(pd.Series(s).rank(pct=True).iloc[-1]),
        raw=False,
    )
    out["body"] = (close - open_).abs()
    out["lower_wick"] = pd.concat([open_, close], axis=1).min(axis=1) - low
    out["bullish_close"] = close > open_
    return out


def _classify_raw_row(
    adx_val: float,
    atr_now: float,
    atr_mean: float,
    px: float,
    vwap_now: float,
    cfg: FastRegimeConfig,
) -> FastRegimeName:
    if not (atr_mean > 0) or np.isnan(adx_val) or np.isnan(atr_now):
        return FastRegimeName.NEUTRAL
    if atr_now > cfg.atr_volatile_mult * atr_mean:
        return FastRegimeName.VOLATILE_TRANSITION
    if adx_val > cfg.adx_trend_threshold and px > vwap_now and atr_now >= atr_mean:
        return FastRegimeName.BULL_TREND
    if adx_val > cfg.adx_trend_threshold and px < vwap_now and atr_now >= atr_mean:
        return FastRegimeName.BEAR_TREND
    if adx_val < cfg.adx_range_threshold and atr_now <= cfg.range_atr_contract_mult * atr_mean:
        return FastRegimeName.RANGE_CRAB
    return FastRegimeName.NEUTRAL


def fast_regime_series(df: pd.DataFrame, cfg: Optional[FastRegimeConfig] = None) -> pd.Series:
    """Bar-by-bar FastRegime with persistence (matches live classifier)."""
    cfg = cfg or FastRegimeConfig()
    close = col(df, "close")
    adx_s = df["adx14"] if "adx14" in df.columns else calc_adx(col(df, "high"), col(df, "low"), close, 14)
    atr_s = df["atr14"] if "atr14" in df.columns else calc_atr(col(df, "high"), col(df, "low"), close, 14)
    atr_mean = atr_s.rolling(20, min_periods=20).mean()
    vwap = df["vwap_24h"] if "vwap_24h" in df.columns else rolling_vwap_24h(df)

    active = FastRegimeName.NEUTRAL
    pending: Optional[FastRegimeName] = None
    pending_count = 0
    names: List[str] = []
    min_bars = cfg.min_bars

    for i in range(len(df)):
        if i + 1 < min_bars:
            names.append(FastRegimeName.NEUTRAL.value)
            continue
        raw = _classify_raw_row(
            float(adx_s.iloc[i]),
            float(atr_s.iloc[i]),
            float(atr_mean.iloc[i]) if not np.isnan(atr_mean.iloc[i]) else 0.0,
            float(close.iloc[i]),
            float(vwap.iloc[i]),
            cfg,
        )
        if raw == active:
            pending = None
            pending_count = 0
        elif raw == pending:
            pending_count += 1
        else:
            pending = raw
            pending_count = 1
        if pending is not None and pending_count >= cfg.persistence_bars:
            active = pending
            pending = None
            pending_count = 0
        names.append(active.value)

    return pd.Series(names, index=df.index, name="fast_regime")


def atr_expansion_bucket(atr: float, atr_mean: float) -> str:
    if not (atr_mean > 0) or np.isnan(atr) or np.isnan(atr_mean):
        return "unknown"
    ratio = atr / atr_mean
    if ratio < 0.85:
        return "contracted"
    if ratio <= 1.15:
        return "neutral"
    if ratio <= 2.0:
        return "expanded"
    return "volatile"


def adx_bucket(adx_val: float) -> str:
    if np.isnan(adx_val):
        return "unknown"
    if adx_val < 20:
        return "low_lt20"
    if adx_val < 25:
        return "mid_20_25"
    return "high_ge25"


def volume_multiple_bucket(vol_mult: float) -> str:
    if np.isnan(vol_mult):
        return "unknown"
    if vol_mult < 0.8:
        return "low_lt0.8"
    if vol_mult < 1.2:
        return "mid_0.8_1.2"
    if vol_mult < 2.0:
        return "high_1.2_2.0"
    return "very_high_ge2"


def vwap_distance_bucket(pct_below_vwap: float) -> str:
    if np.isnan(pct_below_vwap):
        return "unknown"
    if pct_below_vwap <= 0:
        return "above_vwap"
    if pct_below_vwap < 0.003:
        return "slight_0_0.3pct"
    if pct_below_vwap < 0.01:
        return "mod_0.3_1pct"
    return "deep_gt1pct"


def breakout_distance_bucket(dist_atr: float) -> str:
    if np.isnan(dist_atr):
        return "unknown"
    if dist_atr < 0.05:
        return "touch_0_0.05atr"
    if dist_atr < 0.2:
        return "small_0.05_0.2atr"
    if dist_atr < 0.5:
        return "med_0.2_0.5atr"
    return "large_ge0.5atr"


def segment_row(df: pd.DataFrame, i: int, channel_high: Optional[float] = None) -> Dict[str, object]:
    """Common segmentation fields at event bar *i*."""
    close = float(col(df, "close").iloc[i])
    vwap = float(df["vwap_24h"].iloc[i])
    ema50 = float(df["ema50"].iloc[i])
    atr = float(df["atr14"].iloc[i])
    atr_mean = float(df["atr_mean20"].iloc[i])
    vol = float(col(df, "volume").iloc[i])
    vol_med = float(df["vol_median20"].iloc[i])
    vol_mult = vol / vol_med if vol_med > 0 else float("nan")
    ch = channel_high if channel_high is not None else close
    dist_atr = (close - ch) / atr if atr > 0 else float("nan")
    pct_below_vwap = max(0.0, (vwap - close) / vwap) if vwap > 0 else float("nan")
    regime = str(df["fast_regime"].iloc[i])

    return {
        "fast_regime": regime,
        "atr_expansion_bucket": atr_expansion_bucket(atr, atr_mean),
        "above_vwap": close > vwap,
        "above_ema50": close > ema50,
        "volume_multiple": vol_mult,
        "volume_multiple_bucket": volume_multiple_bucket(vol_mult),
        "breakout_distance_atr": dist_atr,
        "breakout_distance_bucket": breakout_distance_bucket(dist_atr),
        "adx_bucket": adx_bucket(float(df["adx14"].iloc[i])),
        "distance_below_vwap_pct": pct_below_vwap,
        "vwap_distance_bucket": vwap_distance_bucket(pct_below_vwap),
        "volume_percentile": float(df["vol_pct_rank100"].iloc[i]),
        "range_crab_or_bear": regime
        in (FastRegimeName.RANGE_CRAB.value, FastRegimeName.BEAR_TREND.value),
        "is_range_crab": regime == FastRegimeName.RANGE_CRAB.value,
        "is_bear_trend": regime == FastRegimeName.BEAR_TREND.value,
    }


def attach_forward_outcomes(
    events: pd.DataFrame,
    df: pd.DataFrame,
    horizons: Sequence[int] = FORWARD_HORIZONS,
) -> pd.DataFrame:
    """Add forward returns, MFE, MAE for each horizon (long-oriented)."""
    if events.empty:
        return events
    close = col(df, "close").values
    high = col(df, "high").values
    low = col(df, "low").values
    n = len(df)
    out = events.copy()
    indices = out["bar_index"].astype(int).values

    for h in horizons:
        fwd_ret = np.full(len(out), np.nan)
        mfe = np.full(len(out), np.nan)
        mae = np.full(len(out), np.nan)
        valid = (indices >= 0) & (indices < n - h)
        idx = indices[valid]
        entry = close[idx]
        good = entry > 0
        idx = idx[good]
        entry = entry[good]
        pos = np.where(valid)[0][good]
        exit_px = close[idx + h]
        fwd_ret[pos] = (exit_px - entry) / entry
        for k, i in enumerate(idx):
            window_high = high[i + 1: i + h + 1]
            window_low = low[i + 1: i + h + 1]
            mfe[pos[k]] = (float(np.max(window_high)) - entry[k]) / entry[k]
            mae[pos[k]] = (entry[k] - float(np.min(window_low))) / entry[k]
        out[f"fwd_ret_{h}"] = fwd_ret
        out[f"mfe_{h}"] = mfe
        out[f"mae_{h}"] = mae
    return out


def next_bar_confirmed(df: pd.DataFrame, indices: np.ndarray) -> np.ndarray:
    """Next bar closes above event bar high (breakout confirmation)."""
    high = col(df, "high").values
    close = col(df, "close").values
    confirmed = np.zeros(len(indices), dtype=bool)
    for j, i in enumerate(indices):
        if i + 1 < len(df):
            confirmed[j] = close[i + 1] > high[i]
    return confirmed


def _regime_breakdown(grp: pd.DataFrame) -> str:
    if "fast_regime" not in grp.columns or grp.empty:
        return "{}"
    counts = grp["fast_regime"].value_counts().to_dict()
    return json.dumps({str(k): int(v) for k, v in counts.items()}, sort_keys=True)


def summarize_events(
    events: pd.DataFrame,
    group_cols: Sequence[str],
    *,
    horizon_col_prefix: str = "fwd_ret_",
) -> pd.DataFrame:
    """Aggregate forward-return metrics and regime breakdown by segment."""
    if events.empty:
        return pd.DataFrame()

    ret_cols = [c for c in events.columns if c.startswith(horizon_col_prefix)]
    rows: List[Dict[str, object]] = []
    base_groups = list(group_cols)

    for hcol in ret_cols:
        h = hcol.replace(horizon_col_prefix, "")
        mfe_col = f"mfe_{h}"
        mae_col = f"mae_{h}"
        valid = events[events[hcol].notna()].copy()
        if valid.empty:
            continue
        grouped = valid.groupby(base_groups, dropna=False)
        for keys, grp in grouped:
            if not isinstance(keys, tuple):
                keys = (keys,)
            row: Dict[str, object] = dict(zip(base_groups, keys))
            row["forward_horizon"] = int(h)
            row["sample_count"] = len(grp)
            rets = grp[hcol].astype(float)
            row["mean_forward_return"] = float(rets.mean())
            row["median_forward_return"] = float(rets.median())
            row["p25_forward_return"] = float(rets.quantile(0.25))
            row["p75_forward_return"] = float(rets.quantile(0.75))
            row["hit_rate_positive"] = float((rets > 0).mean())
            for label, thr in FEE_HIT_THRESHOLDS:
                row[f"hit_rate_above_{label}"] = float((rets >= thr).mean())
            if mfe_col in grp.columns:
                mfe_vals = grp[mfe_col].astype(float)
                row["max_favourable_excursion"] = float(mfe_vals.mean())
            else:
                row["max_favourable_excursion"] = float("nan")
            if mae_col in grp.columns:
                mae_vals = grp[mae_col].astype(float)
                row["max_adverse_excursion"] = float(mae_vals.mean())
            else:
                row["max_adverse_excursion"] = float("nan")
            mfe_m = row["max_favourable_excursion"]
            mae_m = row["max_adverse_excursion"]
            row["mfe_mae_ratio"] = (
                float(mfe_m / mae_m) if mae_m and mae_m > 0 and not np.isnan(mae_m) else float("nan")
            )
            row["regime_breakdown"] = _regime_breakdown(grp)
            rows.append(row)

    return pd.DataFrame(rows)


def load_or_build_btc_frame(
    start: datetime,
    end: datetime,
    *,
    bars_path: Optional[str] = None,
    refresh_cache: bool = False,
) -> pd.DataFrame:
    """Load BTC 5m bars with features and FastRegime; cache under data/research/cache/."""
    cache_path = Path(bars_path) if bars_path else BTC_CACHE_PATH
    ensure_research_dir(cache_path.parent)

    if cache_path.exists() and not refresh_cache:
        feat = pd.read_parquet(cache_path)
        feat.index = pd.DatetimeIndex(feat.index).tz_convert("UTC")
        ts_start = pd.Timestamp(start)
        ts_end = pd.Timestamp(end)
        t0 = ts_start.tz_localize("UTC") if ts_start.tzinfo is None else ts_start.tz_convert("UTC")
        t1 = ts_end.tz_localize("UTC") if ts_end.tzinfo is None else ts_end.tz_convert("UTC")
        feat = feat[(feat.index >= t0) & (feat.index <= t1)]
        if "fast_regime" not in feat.columns:
            feat["fast_regime"] = fast_regime_series(feat)
        return feat

    raw = load_btc_5m_bars(start, end)
    feat = precompute_features(raw)
    if FAST_REGIME_CACHE_PATH.exists() and not refresh_cache:
        fr = pd.read_parquet(FAST_REGIME_CACHE_PATH)
        fr.index = pd.DatetimeIndex(fr.index).tz_convert("UTC")
        aligned = fr.reindex(feat.index)["fast_regime"]
        if aligned.notna().mean() > 0.99:
            feat["fast_regime"] = aligned
        else:
            feat["fast_regime"] = fast_regime_series(feat)
    else:
        feat["fast_regime"] = fast_regime_series(feat)
        fr_out = feat[["fast_regime"]].copy()
        fr_out.to_parquet(FAST_REGIME_CACHE_PATH)

    feat.to_parquet(cache_path)
    return feat


def write_study_outputs(
    events: pd.DataFrame,
    summary: pd.DataFrame,
    report_path: Path,
    *,
    title: str,
    narrative_fn,
) -> None:
    ensure_research_dir(report_path.parent)
    report_path.write_text(narrative_fn(events, summary, title), encoding="utf-8")


def default_date_range() -> Tuple[datetime, datetime]:
    return (
        datetime(2024, 1, 1, tzinfo=timezone.utc),
        datetime(2025, 12, 31, tzinfo=timezone.utc),
    )


def prepare_base_frame(
    start: datetime,
    end: datetime,
    *,
    bars_path: Optional[str] = None,
    max_bars: Optional[int] = None,
) -> pd.DataFrame:
    df = load_btc_5m_bars(start, end, bars_path=bars_path)
    if max_bars is not None and len(df) > max_bars:
        df = df.iloc[-max_bars:].copy()
    feat = precompute_features(df)
    feat["fast_regime"] = fast_regime_series(feat)
    return feat
