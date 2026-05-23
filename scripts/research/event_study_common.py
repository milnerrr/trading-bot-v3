"""Shared utilities for BTC/USD intraday event studies."""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from core.fast_regime import FastRegimeConfig, FastRegimeName  # noqa: E402
from core.intraday_strategies.indicators import (  # noqa: E402
    adx as calc_adx,
    atr as calc_atr,
    bollinger_bands,
    col,
    ema,
    rolling_vwap_24h,
    rsi as calc_rsi,
    z_score,
)
from scripts.research.study_windows import (  # noqa: E402
    FEE_SCENARIOS,
    FULL_RANGE_END,
    FULL_RANGE_START,
    HIT_RATE_THRESHOLDS_PCT,
)

FORWARD_HORIZONS = (3, 6, 12, 24, 48)
MIN_WARMUP = 120
RESEARCH_DIR = REPO_ROOT / "data" / "research"
CACHE_DIR = RESEARCH_DIR / "cache"
BARS_CACHE = CACHE_DIR / "btc_usd_5m.parquet"
REGIME_CACHE = CACHE_DIR / "btc_usd_5m_fast_regime.parquet"


@dataclass(frozen=True)
class StudyConfig:
    symbol: str = "BTC/USD"
    start: str = FULL_RANGE_START
    end: str = FULL_RANGE_END


def synthetic_btc_bars(n: int = 2500, seed: int = 42) -> pd.DataFrame:
    """Deterministic OHLCV for unit tests."""
    idx = pd.date_range("2024-01-01", periods=n, freq="5min", tz="UTC")
    rng = np.random.default_rng(seed)
    ret = rng.normal(0.0, 0.0008, size=n)
    c = 50_000.0 * np.exp(np.cumsum(ret))
    spread = rng.uniform(20, 120, size=n)
    o = c * (1 + rng.normal(0, 0.0002, size=n))
    h = np.maximum(o, c) + spread * 0.5
    low = np.minimum(o, c) - spread * 0.5
    v = 1e6 + rng.uniform(0, 5e5, size=n)
    return pd.DataFrame(
        {"open": o, "high": h, "low": low, "close": c, "volume": v},
        index=idx,
    )


def _fetch_btc_from_alpaca(start: str, end: str, symbol: str) -> pd.DataFrame:
    """Paginated crypto bar fetch (writes through ``data/backtest_cache`` when possible)."""
    os.environ["ASSET_MARKET"] = "crypto"
    import config  # noqa: WPS433
    from alpaca.data.historical import CryptoHistoricalDataClient  # noqa: WPS433
    from alpaca.data.requests import CryptoBarsRequest  # noqa: WPS433
    from alpaca.data.timeframe import TimeFrame, TimeFrameUnit  # noqa: WPS433
    from backtest.bar_cache import BarCache, BarCacheKey  # noqa: WPS433
    from crypto_bars import get_crypto_bars  # noqa: WPS433

    start_dt = pd.Timestamp(start, tz="UTC").to_pydatetime()
    end_dt = pd.Timestamp(end, tz="UTC").to_pydatetime()
    cache = BarCache(REPO_ROOT / "data" / "backtest_cache", enabled=True)
    key = BarCacheKey(
        symbol=symbol.upper(),
        timeframe="5Min",
        start=start_dt,
        end=end_dt,
        feed=getattr(config, "ALPACA_CRYPTO_FEED", None),
        market="crypto",
    )
    hit = cache.read(key)
    if hit is not None and not hit.empty:
        return hit

    client = CryptoHistoricalDataClient(
        api_key=config.ALPACA_DATA_KEY,
        secret_key=config.ALPACA_DATA_SECRET,
    )
    tf = TimeFrame(5, TimeFrameUnit.Minute)
    chunks: List[pd.DataFrame] = []
    chunk_start = start_dt
    while chunk_start < end_dt:
        req = CryptoBarsRequest(
            symbol_or_symbols=symbol.upper(),
            timeframe=tf,
            start=chunk_start,
            end=end_dt,
        )
        raw = get_crypto_bars(client, req).df
        if raw is None or raw.empty:
            break
        if isinstance(raw.index, pd.MultiIndex):
            raw = raw.droplevel("symbol")
        part = raw.reset_index().rename(columns=str.lower)
        part["timestamp"] = pd.to_datetime(part["timestamp"], utc=True)
        part = part.sort_values("timestamp")
        chunks.append(part.set_index("timestamp")[["open", "high", "low", "close", "volume"]])
        last_ts = pd.Timestamp(part["timestamp"].iloc[-1]).tz_convert("UTC")
        chunk_start = (last_ts + pd.Timedelta(minutes=5)).to_pydatetime()
        if len(part) < 100:
            break

    if not chunks:
        raise ValueError(f"No crypto bars returned for {symbol} {start}..{end}")
    out = pd.concat(chunks)
    out = out[~out.index.duplicated(keep="last")].sort_index()
    cache.write(key, out)
    return out.astype(float)


def load_btc_5m_bars(
    cfg: Optional[StudyConfig] = None,
    *,
    synthetic: bool = False,
    refresh_cache: bool = False,
) -> pd.DataFrame:
    """Load BTC/USD 5m bars from research cache or Alpaca (then cache)."""
    if synthetic:
        return synthetic_btc_bars()

    cfg = cfg or StudyConfig()
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    if BARS_CACHE.exists() and not refresh_cache:
        df = pd.read_parquet(BARS_CACHE)
        return _normalize_bars(df)

    df = _fetch_btc_from_alpaca(cfg.start, cfg.end, cfg.symbol)
    df.to_parquet(BARS_CACHE)
    return df


def _normalize_bars(df: pd.DataFrame) -> pd.DataFrame:
    if df is None or df.empty:
        return df
    out = df.copy()
    if "timestamp" in out.columns:
        out["timestamp"] = pd.to_datetime(out["timestamp"], utc=True)
        out = out.set_index("timestamp")
    if out.index.tz is None:
        out.index = out.index.tz_localize("UTC")
    cols = [c for c in ("open", "high", "low", "close", "volume") if c in out.columns]
    return out[cols].astype(float).sort_index()


def vectorized_raw_regime(bars: pd.DataFrame, cfg: Optional[FastRegimeConfig] = None) -> pd.Series:
    """Per-bar raw FastRegime (no persistence), vectorized."""
    cfg = cfg or FastRegimeConfig()
    n = len(bars)
    neutral = pd.Series(FastRegimeName.NEUTRAL.value, index=bars.index)
    if n < cfg.min_bars:
        return neutral

    high = col(bars, "high")
    low = col(bars, "low")
    close = col(bars, "close")
    adx_s = calc_adx(high, low, close, 14)
    atr_s = calc_atr(high, low, close, 14)
    atr_mean = atr_s.rolling(20, min_periods=20).mean()
    vwap = rolling_vwap_24h(bars)

    out = pd.Series(FastRegimeName.NEUTRAL.value, index=bars.index, dtype=object)
    valid = atr_mean > 0

    vol = FastRegimeName.VOLATILE_TRANSITION.value
    out.loc[valid & (atr_s > cfg.atr_volatile_mult * atr_mean)] = vol

    bull = FastRegimeName.BULL_TREND.value
    bear = FastRegimeName.BEAR_TREND.value
    crab = FastRegimeName.RANGE_CRAB.value

    trend_mask = valid & (adx_s > cfg.adx_trend_threshold) & (atr_s >= atr_mean)
    out.loc[trend_mask & (close > vwap)] = bull
    out.loc[trend_mask & (close < vwap)] = bear

    range_mask = valid & (adx_s < cfg.adx_range_threshold) & (
        atr_s <= cfg.range_atr_contract_mult * atr_mean
    )
    out.loc[range_mask] = crab
    return out


def apply_regime_persistence(raw: pd.Series, cfg: Optional[FastRegimeConfig] = None) -> pd.Series:
    cfg = cfg or FastRegimeConfig()
    active = FastRegimeName.NEUTRAL.value
    pending: Optional[str] = None
    pending_count = 0
    out: List[str] = []
    for r in raw:
        if r == active:
            pending = None
            pending_count = 0
        elif r == pending:
            pending_count += 1
        else:
            pending = r
            pending_count = 1
        if pending_count >= cfg.persistence_bars:
            active = r
            pending = None
            pending_count = 0
        out.append(active)
    return pd.Series(out, index=raw.index)


def load_or_build_fast_regime(bars: pd.DataFrame, *, refresh: bool = False) -> Tuple[pd.Series, pd.Series]:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    if REGIME_CACHE.exists() and not refresh:
        reg = pd.read_parquet(REGIME_CACHE)
        reg.index = pd.to_datetime(reg.index, utc=True)
        aligned = reg.reindex(bars.index, method="ffill")
        return aligned["fast_regime_active"], aligned["fast_regime_raw"]

    raw = vectorized_raw_regime(bars)
    active = apply_regime_persistence(raw)
    reg_df = pd.DataFrame(
        {"fast_regime_raw": raw.values, "fast_regime_active": active.values},
        index=bars.index,
    )
    reg_df.to_parquet(REGIME_CACHE)
    return active, raw


def compute_feature_frame(df: pd.DataFrame) -> pd.DataFrame:
    high = col(df, "high")
    low = col(df, "low")
    close = col(df, "close")
    open_ = col(df, "open")
    volume = col(df, "volume")

    atr_s = calc_atr(high, low, close, 14)
    atr_mean = atr_s.rolling(20, min_periods=20).mean()
    adx_s = calc_adx(high, low, close, 14)
    vwap = rolling_vwap_24h(df)
    dist = close - vwap
    vwap_z = dist / dist.rolling(20, min_periods=20).std(ddof=0).replace(0, np.nan)
    close_z = z_score(close, 20)
    bb = bollinger_bands(close, 20, 2.0)
    rsi_s = calc_rsi(close, 14)
    e9 = ema(close, 9)
    e21 = ema(close, 21)
    e50 = ema(close, 50)

    body = (close - open_).abs()
    lower_wick = pd.concat([open_, close], axis=1).min(axis=1) - low
    vol_pct = volume.rolling(100, min_periods=50).apply(
        lambda x: float(pd.Series(x).rank(pct=True).iloc[-1]) if len(x) else np.nan,
        raw=False,
    )

    return pd.DataFrame(
        {
            "open": open_,
            "high": high,
            "low": low,
            "close": close,
            "volume": volume,
            "atr": atr_s,
            "atr_mean": atr_mean,
            "atr_expansion": atr_s / atr_mean.replace(0, np.nan),
            "adx": adx_s,
            "vwap": vwap,
            "vwap_z": vwap_z,
            "close_z": close_z,
            "dist_below_vwap_pct": ((vwap - close) / close.replace(0, np.nan)).clip(lower=0),
            "bb_lower": bb["bb_lower"],
            "bb_upper": bb["bb_upper"],
            "rsi": rsi_s,
            "ema9": e9,
            "ema21": e21,
            "ema50": e50,
            "ema50_slope": e50.diff(5),
            "vwap_slope": vwap.diff(5),
            "lower_wick": lower_wick,
            "body": body.replace(0, np.nan),
            "volume_pct": vol_pct,
        },
        index=df.index,
    )


def bucket_slope(val: float) -> str:
    if pd.isna(val):
        return "unknown"
    if val > 0:
        return "slope_up"
    if val < 0:
        return "slope_down"
    return "slope_flat"


def bucket_atr_expansion(ratio: float) -> str:
    if pd.isna(ratio):
        return "unknown"
    if ratio < 0.9:
        return "atr_contract"
    if ratio <= 1.1:
        return "atr_normal"
    if ratio <= 1.5:
        return "atr_expand"
    return "atr_hot"


def bucket_volume_pct(pct: float) -> str:
    if pd.isna(pct):
        return "unknown"
    if pct < 0.33:
        return "vol_low"
    if pct < 0.66:
        return "vol_mid"
    return "vol_high"


def pullback_depth_atr(row: pd.Series, anchor: str) -> float:
    atr_i = float(row.get("atr", np.nan))
    if not (atr_i > 0):
        return np.nan
    close_i = float(row["close"])
    if anchor == "ema21":
        level = float(row["ema21"])
    elif anchor == "vwap":
        level = float(row["vwap"])
    else:
        level = float(row.get("ema21", close_i))
    return abs(close_i - level) / atr_i


def bucket_pullback_depth(depth_atr: float) -> str:
    if pd.isna(depth_atr):
        return "unknown"
    if depth_atr <= 0.25:
        return "depth_0_25atr"
    if depth_atr <= 0.50:
        return "depth_0_50atr"
    return "depth_deep"


def segment_pullback_row(row: pd.Series, hit: Dict[str, object]) -> Dict[str, str]:
    anchor = str(hit.get("anchor", ""))
    depth = pullback_depth_atr(row, anchor) if anchor else np.nan
    return {
        "fast_regime": str(row.get("fast_regime", "Neutral")),
        "ema50_slope_bucket": bucket_slope(float(row.get("ema50_slope", np.nan))),
        "vwap_slope_bucket": bucket_slope(float(row.get("vwap_slope", np.nan))),
        "atr_expansion_bucket": bucket_atr_expansion(float(row.get("atr_expansion", np.nan))),
        "pullback_depth_bucket": bucket_pullback_depth(depth),
        "volume_pct_bucket": bucket_volume_pct(float(row.get("volume_pct", np.nan))),
    }


def forward_stats(
    feats: pd.DataFrame,
    entry_idx: int,
    horizon: int,
    entry_px: float,
) -> Dict[str, float]:
    end = entry_idx + horizon
    if end >= len(feats):
        return {}
    window = feats.iloc[entry_idx + 1: end + 1]
    highs = window["high"].astype(float)
    lows = window["low"].astype(float)
    close_fwd = float(feats["close"].iloc[end])
    mfe_pct = float((highs.max() - entry_px) / entry_px) if entry_px > 0 else 0.0
    mae_pct = float((entry_px - lows.min()) / entry_px) if entry_px > 0 else 0.0
    ret_pct = float((close_fwd - entry_px) / entry_px) if entry_px > 0 else 0.0

    out: Dict[str, float] = {
        "forward_return_pct": ret_pct,
        "mfe_pct": mfe_pct,
        "mae_pct": mae_pct,
    }
    for thr in HIT_RATE_THRESHOLDS_PCT:
        key = f"hit_above_{thr:.2f}pct".replace(".", "_")
        out[key] = 1.0 if ret_pct >= thr / 100.0 else 0.0
    for fee in FEE_SCENARIOS:
        out[f"fee_clear_mfe_{fee.label}"] = 1.0 if mfe_pct >= fee.edge_gate_1_5x else 0.0
    return out


def collect_events(
    feats: pd.DataFrame,
    detectors: Sequence[Tuple[str, Callable]],
    *,
    window_id: str,
    window_kind: str,
    segment_fn: Callable[[pd.Series, Dict[str, object]], Dict[str, str]],
    cooldown_bars: int = 3,
) -> List[Dict[str, object]]:
    rows: List[Dict[str, object]] = []
    last_fire: Dict[str, int] = {}
    n = len(feats)
    max_h = max(FORWARD_HORIZONS)

    for i in range(MIN_WARMUP, n - max_h - 1):
        row = feats.iloc[i]
        entry_px = float(row["close"])
        for det_name, det_fn in detectors:
            hits = det_fn(feats, i)
            if not hits:
                continue
            for hit in hits:
                event_key = f"{det_name}|{hit.get('param_key', '')}"
                prev = last_fire.get(event_key, -10_000)
                if i - prev < cooldown_bars:
                    continue
                last_fire[event_key] = i
                seg = segment_fn(row, hit)
                base = {
                    "window_id": window_id,
                    "window_kind": window_kind,
                    "timestamp": feats.index[i],
                    "bar_index": i,
                    "entry_price": entry_px,
                    "event_type": det_name,
                    **seg,
                    **{k: hit[k] for k in hit if k not in ("param_key",)},
                }
                if "is_baseline" not in base:
                    base["is_baseline"] = False
                for horizon in FORWARD_HORIZONS:
                    fwd = forward_stats(feats, i, horizon, entry_px)
                    if not fwd:
                        continue
                    rows.append({**base, "horizon_bars": horizon, **fwd})
    return rows


def _agg_group(g: pd.DataFrame) -> pd.Series:
    ret = g["forward_return_pct"]
    mfe = g["mfe_pct"]
    mae = g["mae_pct"]
    row = {
        "sample_count": len(g),
        "mean_forward_return": ret.mean(),
        "median_forward_return": ret.median(),
        "p25_forward_return": ret.quantile(0.25),
        "p75_forward_return": ret.quantile(0.75),
        "hit_rate_positive": (ret > 0).mean(),
        "mean_mfe": mfe.mean(),
        "median_mfe": mfe.median(),
        "mean_mae": mae.mean(),
        "median_mae": mae.median(),
        "mfe_mae_ratio": (mfe.mean() / mae.mean()) if mae.mean() > 0 else np.nan,
    }
    for thr in HIT_RATE_THRESHOLDS_PCT:
        col_name = f"hit_above_{thr:.2f}pct".replace(".", "_")
        if col_name in g.columns:
            row[f"hit_rate_above_{thr:.0f}pct"] = g[col_name].mean()
    for fee in FEE_SCENARIOS:
        fc = f"fee_clear_mfe_{fee.label}"
        if fc in g.columns:
            row[f"fee_clear_rate_{fee.label}"] = g[fc].mean()
    return pd.Series(row)


def summarize_events(rows: List[Dict[str, object]], group_keys: Sequence[str]) -> pd.DataFrame:
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows)
    keys = [k for k in group_keys if k in df.columns]
    return df.groupby(keys, dropna=False).apply(_agg_group).reset_index()


def regime_breakdown(rows: List[Dict[str, object]], event_col: str = "event_type") -> Dict[str, object]:
    if not rows:
        return {}
    df = pd.DataFrame(rows)
    if "fast_regime" not in df.columns:
        return {}
    out: Dict[str, object] = {}
    for (event, regime), g in df.groupby([event_col, "fast_regime"], dropna=False):
        key = f"{event}|{regime}"
        out[key] = {
            "sample_count": len(g),
            "mean_forward_return": float(g["forward_return_pct"].mean()),
            "hit_rate_positive": float((g["forward_return_pct"] > 0).mean()),
        }
    return out


def slice_window(feats: pd.DataFrame, start: str, end: str) -> pd.DataFrame:
    s = pd.Timestamp(start, tz="UTC")
    e = pd.Timestamp(end, tz="UTC") + pd.Timedelta(days=1) - pd.Timedelta(seconds=1)
    return feats.loc[(feats.index >= s) & (feats.index <= e)].copy()


def write_research_report(
    path: Path,
    *,
    topic: str,
    question: str,
    method: str,
    outputs: Sequence[str],
    findings: Sequence[str],
    risks: Sequence[str],
    recommendation: str,
    summary: pd.DataFrame,
    regime_json_path: Optional[Path] = None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        f"# Research report: {topic}",
        "",
        "## Question",
        question,
        "",
        "## Method",
        method,
        "",
        "## Outputs",
    ]
    for o in outputs:
        lines.append(f"- `{o}`")
    if regime_json_path:
        lines.append(f"- `{regime_json_path}`")
    lines.extend(["", "## Main findings"])
    for f in findings:
        lines.append(f"- {f}")
    lines.extend(["", "## Tables", ""])
    if summary.empty:
        lines.append("_No aggregated results._")
    else:
        sub = summary.copy()
        if "horizon_bars" in sub.columns:
            sub = sub[sub["horizon_bars"] == 12]
        if "mean_forward_return" in sub.columns and "sample_count" in sub.columns:
            sub = sub[sub["sample_count"] >= 5]
            sub = sub.sort_values("mean_forward_return", ascending=False).head(20)
        lines.append("```")
        lines.append(sub.to_string(index=False))
        lines.append("```")
    lines.extend(["", "## Risks"])
    for r in risks:
        lines.append(f"- {r}")
    lines.extend(["", "## Recommendation", recommendation, ""])
    path.write_text("\n".join(lines), encoding="utf-8")
