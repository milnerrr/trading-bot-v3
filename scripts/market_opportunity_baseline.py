#!/usr/bin/env python3
"""Event-agnostic BTC/USD 5m forward-return baseline (research only).

Reads cached bars via ``AllocationBacktester`` / ``BarCache`` when available;
otherwise fetches from Alpaca in monthly chunks. Writes outputs under
``data/research/``.
"""

from __future__ import annotations

import argparse
import os
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
OUTPUT_DIR = REPO_ROOT / "data" / "research"

HORIZONS = (3, 6, 12, 24, 48)
HIT_THRESHOLDS = (
    ("hit_rate_positive", 0.0),
    ("hit_rate_above_0_30pct", 0.0030),
    ("hit_rate_above_0_45pct", 0.0045),
    ("hit_rate_above_0_60pct", 0.0060),
    ("hit_rate_above_0_75pct", 0.0075),
)

DEV_WINDOWS: Tuple[Tuple[str, datetime, datetime], ...] = (
    ("dev_2024_q1", datetime(2024, 1, 1, tzinfo=timezone.utc), datetime(2024, 4, 1, tzinfo=timezone.utc)),
    ("dev_2024_q3", datetime(2024, 7, 1, tzinfo=timezone.utc), datetime(2024, 10, 1, tzinfo=timezone.utc)),
    ("dev_2025_q1", datetime(2025, 1, 1, tzinfo=timezone.utc), datetime(2025, 4, 1, tzinfo=timezone.utc)),
    (
        "dev_2026_02_18_05_18",
        datetime(2026, 2, 18, tzinfo=timezone.utc),
        datetime(2026, 5, 19, tzinfo=timezone.utc),
    ),
)

VAL_WINDOWS: Tuple[Tuple[str, datetime, datetime], ...] = (
    ("val_2024_q2", datetime(2024, 4, 1, tzinfo=timezone.utc), datetime(2024, 7, 1, tzinfo=timezone.utc)),
    ("val_2024_q4", datetime(2024, 10, 1, tzinfo=timezone.utc), datetime(2025, 1, 1, tzinfo=timezone.utc)),
    ("val_2025_q2", datetime(2025, 4, 1, tzinfo=timezone.utc), datetime(2025, 7, 1, tzinfo=timezone.utc)),
    ("val_2025_q4", datetime(2025, 10, 1, tzinfo=timezone.utc), datetime(2026, 1, 1, tzinfo=timezone.utc)),
)


@dataclass(frozen=True)
class WindowSpec:
    name: str
    start: datetime
    end: datetime
    kind: str


def _all_windows() -> List[WindowSpec]:
    out: List[WindowSpec] = []
    for name, s, e in DEV_WINDOWS:
        out.append(WindowSpec(name, s, e, "development"))
    for name, s, e in VAL_WINDOWS:
        out.append(WindowSpec(name, s, e, "validation"))
    return out


def _window_label(ts: pd.Timestamp) -> str:
    t = ts.tz_convert("UTC") if ts.tzinfo else ts.tz_localize("UTC")
    for w in _all_windows():
        if w.start <= t.to_pydatetime() < w.end:
            return w.name
    return "outside_labeled_windows"


def _fetch_bars(symbol: str, start: datetime, end: datetime) -> pd.DataFrame:
    os.environ.setdefault("ASSET_MARKET", "crypto")
    import config  # noqa: WPS433

    config.ASSET_MARKET = "crypto"
    from backtest.backtester import AllocationBacktester  # noqa: WPS433

    bt = AllocationBacktester()
    chunks: List[pd.DataFrame] = []
    cursor = pd.Timestamp(start)
    end_ts = pd.Timestamp(end)
    if cursor.tzinfo is None:
        cursor = cursor.tz_localize("UTC")
    else:
        cursor = cursor.tz_convert("UTC")
    if end_ts.tzinfo is None:
        end_ts = end_ts.tz_localize("UTC")
    else:
        end_ts = end_ts.tz_convert("UTC")
    while cursor < end_ts:
        nxt = min(cursor + pd.DateOffset(months=1), end_ts)
        part = bt.fetch_intraday_bars(
            symbol,
            cursor.to_pydatetime(),
            nxt.to_pydatetime(),
            minutes=5,
        )
        if part is not None and not part.empty:
            chunks.append(part)
        cursor = nxt
    if not chunks:
        raise RuntimeError(f"No bars loaded for {symbol} {start} -> {end}")
    df = pd.concat(chunks)
    df = df[~df.index.duplicated(keep="last")].sort_index()
    return df


def _compute_fast_regime(bars: pd.DataFrame) -> pd.Series:
    """Replay ``FastRegimeClassifier`` on precomputed indicator columns."""
    from core.fast_regime import FastRegimeClassifier, FastRegimeName, FastRegimeConfig  # noqa: WPS433
    from core.intraday_strategies.indicators import adx as calc_adx
    from core.intraday_strategies.indicators import atr as calc_atr
    from core.intraday_strategies.indicators import col, rolling_vwap_24h

    cfg = FastRegimeConfig()
    high = col(bars, "high")
    low = col(bars, "low")
    close = col(bars, "close")
    adx_s = calc_adx(high, low, close, 14)
    atr_s = calc_atr(high, low, close, 14)
    atr_mean = atr_s.rolling(20, min_periods=20).mean()
    vwap = rolling_vwap_24h(bars)

    clf = FastRegimeClassifier(cfg)
    active_names: List[str] = []

    def _raw_at(i: int) -> FastRegimeName:
        if i + 1 < cfg.min_bars:
            return FastRegimeName.NEUTRAL
        adx_val = float(adx_s.iloc[i])
        atr_now = float(atr_s.iloc[i])
        atr_m = float(atr_mean.iloc[i])
        if not (atr_m > 0):
            return FastRegimeName.NEUTRAL
        px = float(close.iloc[i])
        vwap_now = float(vwap.iloc[i])
        if atr_now > cfg.atr_volatile_mult * atr_m:
            return FastRegimeName.VOLATILE_TRANSITION
        if adx_val > cfg.adx_trend_threshold and px > vwap_now and atr_now >= atr_m:
            return FastRegimeName.BULL_TREND
        if adx_val > cfg.adx_trend_threshold and px < vwap_now and atr_now >= atr_m:
            return FastRegimeName.BEAR_TREND
        if adx_val < cfg.adx_range_threshold and atr_now <= cfg.range_atr_contract_mult * atr_m:
            return FastRegimeName.RANGE_CRAB
        return FastRegimeName.NEUTRAL

    for i in range(len(bars)):
        raw = _raw_at(i)
        st = clf.state
        st.raw = raw
        st.history.append(raw)
        if raw == st.active:
            st.pending = None
            st.pending_count = 0
        elif raw == st.pending:
            st.pending_count += 1
        else:
            st.pending = raw
            st.pending_count = 1
        if st.pending_count >= cfg.persistence_bars:
            st.active = raw
            st.pending = None
            st.pending_count = 0
        active_names.append(st.active.value)
    return pd.Series(active_names, index=bars.index, name="fast_regime")


def _enrich_features(bars: pd.DataFrame) -> pd.DataFrame:
    from core.intraday_strategies.indicators import atr as calc_atr
    from core.intraday_strategies.indicators import col, ema, rolling_vwap_24h

    out = bars.copy()
    high = col(out, "high")
    low = col(out, "low")
    close = col(out, "close")
    volume = col(out, "volume")

    atr_s = calc_atr(high, low, close, 14)
    atr_mean = atr_s.rolling(20, min_periods=20).mean()
    out["atr"] = atr_s
    out["atr_20_mean"] = atr_mean
    out["atr_ratio"] = atr_s / atr_mean.replace(0, np.nan)
    out["vwap_24h"] = rolling_vwap_24h(out)
    out["ema50"] = ema(close, 50)
    out["above_vwap"] = (close > out["vwap_24h"]).astype(int)
    out["above_ema50"] = (close > out["ema50"]).astype(int)
    out["hour_utc"] = out.index.hour

    # Rolling 5-day volume rank (288 bars/day on crypto).
    win = 288 * 5
    roll_min = volume.rolling(win, min_periods=288).min()
    roll_max = volume.rolling(win, min_periods=288).max()
    span = (roll_max - roll_min).replace(0, np.nan)
    out["volume_pct"] = ((volume - roll_min) / span).clip(0.0, 1.0)

    def _tertile_bucket(series: pd.Series, labels: Tuple[str, str, str]) -> pd.Series:
        pct = series.replace([np.inf, -np.inf], np.nan).rank(pct=True, method="average")
        return pd.cut(
            pct,
            bins=[0.0, 1.0 / 3.0, 2.0 / 3.0, 1.0001],
            labels=list(labels),
            include_lowest=True,
        )

    out["vol_bucket"] = _tertile_bucket(out["atr_ratio"], ("low_vol", "mid_vol", "high_vol"))
    out["volume_bucket"] = _tertile_bucket(out["volume_pct"], ("low_vol_pct", "mid_vol_pct", "high_vol_pct"))
    return out


def _forward_metrics(
    close: np.ndarray, high: np.ndarray, low: np.ndarray, h: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    c = pd.Series(close, dtype=float)
    hi = pd.Series(high, dtype=float)
    lo = pd.Series(low, dtype=float)
    fwd = (c.shift(-h) / c - 1.0).to_numpy(dtype=float)
    future_high = hi.shift(-1).rolling(h, min_periods=h).max()
    future_low = lo.shift(-1).rolling(h, min_periods=h).min()
    mfe = (future_high / c - 1.0).to_numpy(dtype=float)
    mae = ((c - future_low) / c).to_numpy(dtype=float)
    return fwd, mfe, mae


def _build_bar_table(bars: pd.DataFrame) -> pd.DataFrame:
    enriched = _enrich_features(bars)
    regime = _compute_fast_regime(bars)
    enriched["fast_regime"] = regime.values
    enriched["window_tag"] = [_window_label(ts) for ts in enriched.index]

    close = enriched["close"].to_numpy(dtype=float)
    high = enriched["high"].to_numpy(dtype=float)
    low = enriched["low"].to_numpy(dtype=float)

    rows: Dict[str, List[float]] = {"timestamp": list(enriched.index.astype(str))}
    for col_name in (
        "window_tag",
        "fast_regime",
        "vol_bucket",
        "volume_bucket",
        "above_vwap",
        "above_ema50",
        "hour_utc",
        "atr_ratio",
        "volume_pct",
    ):
        rows[col_name] = enriched[col_name].tolist() if col_name in enriched else []

    for h in HORIZONS:
        fwd, mfe, mae = _forward_metrics(close, high, low, h)
        rows[f"forward_return_{h}b"] = fwd.tolist()
        rows[f"mfe_{h}b"] = mfe.tolist()
        rows[f"mae_{h}b"] = mae.tolist()
        rows[f"mfe_mae_ratio_{h}b"] = (mfe / np.where(mae > 0, mae, np.nan)).tolist()

    return pd.DataFrame(rows)


def _summarize_group(df: pd.DataFrame, horizon: int, segment_dim: str, segment_value: str) -> Dict[str, object]:
    col = f"forward_return_{horizon}b"
    mfe_col = f"mfe_{horizon}b"
    mae_col = f"mae_{horizon}b"
    ratio_col = f"mfe_mae_ratio_{horizon}b"
    sub = df[df[segment_dim].astype(str) == str(segment_value)].copy()
    rets = sub[col].dropna()
    if rets.empty:
        return {}
    mfe = sub[mfe_col].dropna()
    mae = sub[mae_col].dropna()
    ratio = sub[ratio_col].replace([np.inf, -np.inf], np.nan).dropna()

    row: Dict[str, object] = {
        "segment_dimension": segment_dim,
        "segment_value": segment_value,
        "horizon_bars": horizon,
        "horizon_minutes": horizon * 5,
        "sample_count": int(len(rets)),
        "mean_forward_return": float(rets.mean()),
        "median_forward_return": float(rets.median()),
        "p25_forward_return": float(rets.quantile(0.25)),
        "p75_forward_return": float(rets.quantile(0.75)),
        "max_favourable_excursion": float(mfe.mean()) if not mfe.empty else np.nan,
        "max_adverse_excursion": float(mae.mean()) if not mae.empty else np.nan,
        "mfe_mae_ratio": float(ratio.mean()) if not ratio.empty else np.nan,
    }
    for name, thr in HIT_THRESHOLDS:
        row[name] = float((rets > thr).mean())
    if segment_dim == "window_tag":
        row["window_kind"] = (
            "development"
            if str(segment_value).startswith("dev_")
            else "validation"
            if str(segment_value).startswith("val_")
            else "other"
        )
    return row


def _build_summary(bar_df: pd.DataFrame) -> pd.DataFrame:
    segment_dims = (
        "all",
        "window_tag",
        "fast_regime",
        "vol_bucket",
        "volume_bucket",
        "above_vwap",
        "above_ema50",
        "hour_utc",
    )
    records: List[Dict[str, object]] = []
    for h in HORIZONS:
        valid = bar_df.dropna(subset=[f"forward_return_{h}b"])
        for dim in segment_dims:
            if dim == "all":
                values = ["all"]
                frame = valid.assign(all="all")
            else:
                if dim not in valid.columns:
                    continue
                frame = valid.dropna(subset=[dim])
                values = sorted(frame[dim].astype(str).unique())
            for val in values:
                rec = _summarize_group(frame, h, dim, val)
                if rec:
                    records.append(rec)
    return pd.DataFrame(records)


def _regime_breakdown(summary: pd.DataFrame) -> pd.DataFrame:
    mask = summary["segment_dimension"] == "fast_regime"
    return summary.loc[mask].copy()


def _write_report(bar_df: pd.DataFrame, summary: pd.DataFrame, path: Path) -> None:
    lines: List[str] = [
        "# Research report: Market opportunity baseline",
        "",
        "## Question",
        "Does BTC/USD on 5-minute bars exhibit enough unconditional forward movement "
        "(before any entry signal) to support intraday long-only trading after realistic "
        "fee hurdles?",
        "",
        "## Method",
        "- **Data:** Alpaca crypto 5m OHLCV for `BTC/USD`, cached under `data/backtest_cache` "
        "(or user cache fallback).",
        "- **Range:** 2024-01-01 through 2026-05-18 (labeled dev/val quarter windows plus "
        "outside periods).",
        "- **Event model:** Every bar with a full forward window (no strategy entries).",
        f"- **Horizons (bars / minutes):** {', '.join(f'{h}b/{h*5}m' for h in HORIZONS)}.",
        "- **Segments:** FastRegime (3-bar persistence), ATR/ATR\\_20 tertiles, VWAP side, "
        "EMA50 side, volume percentile tertile, hour UTC, research window tags.",
        "- **Excursions:** MFE/MAE from bar close over each horizon (long-oriented).",
        "",
        "## Outputs",
        "- `data/research/market_opportunity_forward_returns.csv` — per-bar forward metrics.",
        "- `data/research/market_opportunity_summary.csv` — aggregated segment × horizon stats.",
        "- `data/research/market_opportunity_report.md` — this file.",
        "",
        "## Main findings",
    ]

    all_mask = (summary["segment_dimension"] == "all") & (summary["segment_value"] == "all")
    all_sum = summary.loc[all_mask].sort_values("horizon_bars")
    if not all_sum.empty:
        best_ratio = all_sum.loc[all_sum["mfe_mae_ratio"].idxmax()]
        n_bars = int(all_sum["sample_count"].iloc[0])
        lines.append(
            f"- Unconditional sample: {n_bars:,} bars with complete 48-bar forward windows."
        )
        for _, r in all_sum.iterrows():
            h = int(r["horizon_bars"])
            lines.append(
                f"- **{h} bars ({h*5} min):** median fwd {r['median_forward_return']*100:.3f}%, "
                f"hit>0 {r['hit_rate_positive']*100:.1f}%, hit≥0.30% {r['hit_rate_above_0_30pct']*100:.1f}%, "
                f"hit≥0.45% {r['hit_rate_above_0_45pct']*100:.1f}%, MFE/MAE {r['mfe_mae_ratio']:.2f}."
            )
        lines.append(
            f"- Best unconditional MFE/MAE among horizons: **{int(best_ratio['horizon_bars'])} bars** "
            f"(ratio {best_ratio['mfe_mae_ratio']:.2f})."
        )

    regime = _regime_breakdown(summary)
    if not regime.empty:
        h12 = regime[regime["horizon_bars"] == 12].sort_values("median_forward_return", ascending=False)
        if not h12.empty:
            top = h12.head(3)
            lines.append("- **Regimes with highest median 12-bar forward return:**")
            for _, r in top.iterrows():
                lines.append(
                    f"  - {r['segment_value']}: median {r['median_forward_return']*100:.3f}% "
                    f"(n={int(r['sample_count']):,})"
                )

    lines.extend(
        [
            "",
            "## Tables",
            "",
            "### All bars — horizon sweep",
            "",
            _df_to_md(all_sum[
                [
                    "horizon_bars",
                    "horizon_minutes",
                    "sample_count",
                    "median_forward_return",
                    "hit_rate_positive",
                    "hit_rate_above_0_30pct",
                    "hit_rate_above_0_45pct",
                    "hit_rate_above_0_60pct",
                    "hit_rate_above_0_75pct",
                    "mfe_mae_ratio",
                ]
            ]),
            "",
            "### FastRegime @ 12 bars",
            "",
        ]
    )
    if not regime.empty:
        h12 = regime[regime["horizon_bars"] == 12].sort_values("median_forward_return", ascending=False)
        lines.append(
            _df_to_md(
                h12[
                    [
                        "segment_value",
                        "sample_count",
                        "median_forward_return",
                        "hit_rate_above_0_30pct",
                        "hit_rate_above_0_45pct",
                        "mfe_mae_ratio",
                    ]
                ]
            )
        )

    lines.extend(
        [
            "",
            "## Risks",
            "- **Leakage:** Forward columns are shifted; features use only data ≤ bar close. "
            "2026-02–2026-05 window was used heavily elsewhere — treat as exploratory, not holdout.",
            "- **Fees:** Round-trip 0.30–0.50% taker stacks require moves above those levels; "
            "unconditional hit rates overstate tradability.",
            "- **Long-only framing:** Adverse moves on shorts ignored; bear segments may look fine "
            "for longs by chance.",
            "- **Volume zeros:** Some Alpaca crypto bars report `volume=0`; volume buckets are noisy.",
            "",
            "## Recommendation",
        ]
    )

    if not all_sum.empty:
        h48 = all_sum[all_sum["horizon_bars"] == 48].iloc[0]
        h3 = all_sum[all_sum["horizon_bars"] == 3].iloc[0]
        if h48["hit_rate_above_0_30pct"] > h3["hit_rate_above_0_30pct"] * 1.1:
            rec = (
                "**Conditional yes for horizon research, not yet a strategy.** "
                "12–48 bar horizons show better fee-clearing frequency and MFE/MAE than 3–6 bars. "
                "Next step: test *conditional* entries (e.g. BullTrend + above VWAP + mid vol) "
                "on 12–24 bar holds — not unconditional every-bar longs."
            )
        else:
            rec = (
                "**No** as a blind long-every-bar approach; edge is too thin after fees. "
                "Only pursue if a discrete entry filter lifts hit≥0.45% materially above baseline."
            )
        lines.append(rec)

    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _df_to_md(df: pd.DataFrame) -> str:
    if df.empty:
        return "_No rows._"
    out = df.copy()
    for c in out.columns:
        if "return" in c or "hit_rate" in c:
            if "hit_rate" in c:
                out[c] = (out[c].astype(float) * 100).map(lambda x: f"{x:.2f}%")
            else:
                out[c] = (out[c].astype(float) * 100).map(lambda x: f"{x:.3f}%")
        elif c == "mfe_mae_ratio":
            out[c] = out[c].astype(float).map(lambda x: f"{x:.2f}")
        elif c == "sample_count":
            out[c] = out[c].astype(int).map(lambda x: f"{x:,}")
    header = "| " + " | ".join(out.columns) + " |"
    sep = "| " + " | ".join("---" for _ in out.columns) + " |"
    body = ["| " + " | ".join(str(v) for v in row) + " |" for row in out.to_numpy()]
    return "\n".join([header, sep] + body)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="BTC/USD 5m market opportunity baseline")
    parser.add_argument("--symbol", default="BTC/USD")
    parser.add_argument("--start", default="2024-01-01")
    parser.add_argument("--end", default="2026-05-19")
    parser.add_argument("--output-dir", default=str(OUTPUT_DIR))
    args = parser.parse_args(argv)

    start = datetime.fromisoformat(args.start).replace(tzinfo=timezone.utc)
    end = datetime.fromisoformat(args.end).replace(tzinfo=timezone.utc)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    bars = _fetch_bars(args.symbol, start, end)
    bar_df = _build_bar_table(bars)
    summary = _build_summary(bar_df)

    fwd_path = out_dir / "market_opportunity_forward_returns.csv"
    sum_path = out_dir / "market_opportunity_summary.csv"
    report_path = out_dir / "market_opportunity_report.md"

    bar_df.to_csv(fwd_path, index=False)
    summary.to_csv(sum_path, index=False)
    _write_report(bar_df, summary, report_path)

    print(f"Wrote {fwd_path} ({len(bar_df):,} rows)")
    print(f"Wrote {sum_path} ({len(summary):,} rows)")
    print(f"Wrote {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
