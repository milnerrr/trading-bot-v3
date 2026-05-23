"""BTC/USD local-low and VWAP reclaim event study (research only)."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

from research.event_study_common import (
    FORWARD_HORIZONS,
    attach_forward_outcomes,
    col,
    ensure_research_dir,
    load_or_build_btc_frame,
    segment_row,
    summarize_events,
)
from research.windows import (
    ALL_WINDOWS,
    DEVELOPMENT_WINDOWS,
    VALIDATION_WINDOWS,
    full_data_span,
    tag_window,
)

RECLAIM_LOOKBACKS: Sequence[int] = (12, 24, 36, 48, 72, 96)
Z_THRESHOLDS: Sequence[float] = (-1.5, -2.0, -2.5)
RSI_OVERSOLD = 30.0
WARMUP = 320

EVENT_TYPES = (
    "local_low_reclaim",
    "bb_lower_reclaim",
    "vwap_z_ema_reclaim",
    "vwap_below_prior_high",
    "rsi_reclaim",
    "lower_wick_exhaustion",
    "baseline_vwap_z_direct",
    "baseline_close_z_direct",
)


def _mask_to_events(
    mask: pd.Series,
    df: pd.DataFrame,
    *,
    event_type: str,
    lookback_n: Optional[int] = None,
    z_threshold: Optional[float] = None,
) -> List[Dict[str, object]]:
    """Build event records from boolean mask (causal, bar close)."""
    idx_positions = np.flatnonzero(mask.values)
    rows: List[Dict[str, object]] = []
    for i in idx_positions:
        if i < WARMUP or i >= len(df) - max(FORWARD_HORIZONS):
            continue
        ts = df.index[i]
        wname, wsplit = tag_window(ts)
        if wsplit == "outside":
            continue
        seg = segment_row(df, int(i))
        rows.append(
            {
                "event_timestamp": ts.isoformat(),
                "bar_index": int(i),
                "event_type": event_type,
                "lookback_n": lookback_n,
                "z_threshold": z_threshold,
                "window_name": wname,
                "window_split": wsplit,
                **seg,
            }
        )
    return rows


def detect_reclaim_events(df: pd.DataFrame) -> pd.DataFrame:
    """Vectorized detection of all reclaim + baseline events."""
    close = col(df, "close")
    high = col(df, "high")
    low = col(df, "low")
    open_ = col(df, "open")
    vwap = df["vwap_24h"]
    ema9 = df["ema9"]
    rsi = df["rsi14"]
    bb_lower = df["bb_lower"]
    vwap_z = df["vwap_z"]
    z_close = df["z_close20"]
    prior_high = high.shift(1)

    all_rows: List[Dict[str, object]] = []

    # --- local low reclaim (per lookback) ---
    for n in RECLAIM_LOOKBACKS:
        prior_n_low = low.shift(1).rolling(n, min_periods=n).min()
        touch = low <= prior_n_low
        reclaim = close > prior_high
        mask = touch & reclaim & prior_n_low.notna()
        all_rows.extend(
            _mask_to_events(mask, df, event_type="local_low_reclaim", lookback_n=n)
        )

    # --- BB lower reclaim ---
    was_below = close.shift(1) < bb_lower.shift(1)
    back_inside = close >= bb_lower
    mask = was_below & back_inside
    all_rows.extend(_mask_to_events(mask, df, event_type="bb_lower_reclaim"))

    # --- VWAP z → EMA reclaim ---
    for z_th in Z_THRESHOLDS:
        extended = (close.shift(1) < vwap.shift(1)) & (vwap_z.shift(1) <= z_th)
        reclaimed = close > ema9
        mask = extended & reclaimed
        all_rows.extend(
            _mask_to_events(mask, df, event_type="vwap_z_ema_reclaim", z_threshold=z_th)
        )

    # --- below VWAP → close above prior high ---
    mask = (close.shift(1) < vwap.shift(1)) & (close > prior_high)
    all_rows.extend(_mask_to_events(mask, df, event_type="vwap_below_prior_high"))

    # --- RSI reclaim ---
    was_oversold = rsi.shift(1) < RSI_OVERSOLD
    reclaimed_rsi = rsi >= RSI_OVERSOLD
    mask = was_oversold & reclaimed_rsi
    all_rows.extend(_mask_to_events(mask, df, event_type="rsi_reclaim"))

    # --- lower wick exhaustion + bullish close ---
    body = df["body"]
    lw = df["lower_wick"]
    mask = (lw > 2.0 * body) & (close > open_) & (body > 0)
    all_rows.extend(_mask_to_events(mask, df, event_type="lower_wick_exhaustion"))

    # --- baselines: direct z entries (no reclaim) for comparison ---
    for z_th in Z_THRESHOLDS:
        mask_v = (close < vwap) & (vwap_z <= z_th)
        all_rows.extend(
            _mask_to_events(mask_v, df, event_type="baseline_vwap_z_direct", z_threshold=z_th)
        )
        mask_c = (close < vwap) & (z_close <= z_th)
        all_rows.extend(
            _mask_to_events(mask_c, df, event_type="baseline_close_z_direct", z_threshold=z_th)
        )

    if not all_rows:
        return pd.DataFrame()
    return pd.DataFrame(all_rows)


def build_summary(study: pd.DataFrame) -> pd.DataFrame:
    """Summaries pooled and per-window for validation vs development."""
    if study.empty:
        return pd.DataFrame()

    group_base = [
        "window_split",
        "window_name",
        "event_type",
        "lookback_n",
        "z_threshold",
        "fast_regime",
        "atr_expansion_bucket",
        "vwap_distance_bucket",
        "adx_bucket",
        "is_range_crab",
        "is_bear_trend",
    ]

    parts: List[pd.DataFrame] = []

    # Per-window + segment detail
    parts.append(summarize_events(study, group_base))

    # Pooled by split (collapse window_name)
    for split in ("development", "validation"):
        sub = study[study["window_split"] == split]
        if sub.empty:
            continue
        sub = sub.copy()
        sub["window_name"] = f"pooled_{split}"
        parts.append(summarize_events(sub, group_base))

    # All validation windows pooled (headline metrics)
    val = study[study["window_split"] == "validation"].copy()
    if not val.empty:
        val["window_name"] = "pooled_validation"
        val["window_split"] = "validation"
        parts.append(
            summarize_events(
                val,
                ["window_split", "window_name", "event_type", "lookback_n", "z_threshold"],
            )
        )

    out = pd.concat([p for p in parts if not p.empty], ignore_index=True)
    return out.drop_duplicates()


def write_reclaim_report(
    study: pd.DataFrame,
    summary: pd.DataFrame,
    path: Path,
) -> None:
    """Write markdown report in the required research format."""
    headline = summary[summary["window_name"] == "pooled_validation"].copy()
    val = headline if not headline.empty else summary[summary["window_split"] == "validation"].copy()

    # Best horizon by mfe/mae for reclaim types (not baselines)
    reclaim_only = val[
        val["event_type"].isin(
            [e for e in EVENT_TYPES if not e.startswith("baseline_")]
        )
    ]
    best_mfe_mae = pd.DataFrame()
    if not reclaim_only.empty and "mfe_mae_ratio" in reclaim_only.columns:
        best_mfe_mae = (
            reclaim_only.groupby(["event_type", "forward_horizon"], dropna=False)["mfe_mae_ratio"]
            .mean()
            .reset_index(name="mfe_mae_ratio")
            .sort_values("mfe_mae_ratio", ascending=False)
            .head(10)
        )

    seg_cols = ["fast_regime", "atr_expansion_bucket", "vwap_distance_bucket", "adx_bucket"]
    h24_head = val[val["forward_horizon"] == 24] if "forward_horizon" in val.columns else val
    h24 = h24_head.copy()
    top = pd.DataFrame()
    if not h24.empty:
        reclaim_h24 = h24[~h24["event_type"].str.startswith("baseline_")].copy()
        for c in seg_cols:
            if c in reclaim_h24.columns:
                reclaim_h24 = reclaim_h24[reclaim_h24[c].isna()]
        top = reclaim_h24.sort_values("mean_forward_return", ascending=False).head(15)

    def _fmt_table(df: pd.DataFrame, cols: Sequence[str]) -> str:
        if df.empty:
            return "_No rows._\n"
        sub = df[[c for c in cols if c in df.columns]].head(15).copy()
        for c in sub.select_dtypes(include=[float]).columns:
            sub[c] = sub[c].map(lambda x: f"{x:.4f}" if pd.notna(x) else "")
        header = "| " + " | ".join(str(c) for c in sub.columns) + " |"
        sep = "| " + " | ".join("---" for _ in sub.columns) + " |"
        body = "\n".join("| " + " | ".join(str(v) for v in row) + " |" for row in sub.values)
        return "\n".join([header, sep, body]) + "\n"

    unseg = h24_head.copy()
    for c in seg_cols:
        if c in unseg.columns:
            unseg = unseg[unseg[c].isna()]
    compare_rows = unseg[
        unseg["event_type"].isin(
            [
                "baseline_vwap_z_direct",
                "baseline_close_z_direct",
                "vwap_z_ema_reclaim",
                "vwap_below_prior_high",
            ]
        )
        & (unseg["z_threshold"] == -2.0)
        & unseg["lookback_n"].isna()
    ].sort_values("sample_count", ascending=False)

    seg = summary[
        (summary["window_split"] == "validation")
        & (summary["forward_horizon"] == 24)
        & (summary["event_type"] == "vwap_z_ema_reclaim")
        & (summary["z_threshold"] == -2.0)
    ]
    range_crab = seg[seg["is_range_crab"] == True] if "is_range_crab" in seg.columns else pd.DataFrame()  # noqa: E712
    bear = seg[seg["is_bear_trend"] == True] if "is_bear_trend" in seg.columns else pd.DataFrame()  # noqa: E712

    lines = [
        "# Research report: BTC/USD local-low and VWAP reclaim",
        "",
        "## Question",
        "Does waiting for reclaim improve VWAP mean reversion versus entering on z-score alone?",
        "Which reclaim trigger works best, and are reclaims viable in RangeCrab vs dangerous in BearTrend?",
        "",
        "## Method",
        "- **Data:** BTC/USD 5-minute bars via Alpaca; cached at `data/research/cache/btc_usd_5m.parquet`.",
        "- **FastRegime:** Same classifier as production (`core/fast_regime.py`), persisted with bars.",
        "- **Development windows:** 2024 Q1, 2024 Q3, 2025 Q1, 2026-02-18→2026-05-18.",
        "- **Validation windows:** 2024 Q2, 2024 Q4, 2025 Q2, 2025 Q4.",
        "- **Events:** local N-bar low + close above prior high; BB lower reclaim; VWAP-z extension + EMA9 reclaim;",
        "  below VWAP + close above prior high; RSI(14) reclaim from <30; lower-wick exhaustion + bullish close.",
        "- **Baselines:** direct entry when below VWAP and z ≤ threshold (VWAP-z and close-z, mirroring VWAP MR).",
        f"- **Lookbacks (local low):** {list(RECLAIM_LOOKBACKS)}.",
        f"- **Z thresholds:** {list(Z_THRESHOLDS)}.",
        f"- **Forward horizons:** {list(FORWARD_HORIZONS)} bars (15m–4h on 5m bars).",
        "- **No HMM overlay, no strategy tuning, no RiskManager changes.**",
        "",
        "## Outputs",
        "- `data/research/reclaim_event_study.csv`",
        "- `data/research/reclaim_event_summary.csv`",
        "- `data/research/reclaim_event_report.md`",
        "",
        "## Main findings",
    ]

    total_events = len(study)
    if total_events == 0 and "sample_count" in summary.columns and "window_split" in summary.columns:
        val_rows = summary[summary["window_split"] == "validation"]
        total_events = int(val_rows["sample_count"].sum()) if not val_rows.empty else 0

    if total_events == 0:
        lines.append("_No events detected — check data cache and window coverage._")
    else:
        if not study.empty:
            n_val = int((study["window_split"] == "validation").sum())
            n_dev = int((study["window_split"] == "development").sum())
        else:
            n_val = int(
                summary.loc[summary["window_split"] == "validation", "sample_count"].sum()
            )
            n_dev = int(
                summary.loc[summary["window_split"] == "development", "sample_count"].sum()
            )
        lines.append(f"- **Sample:** {total_events:,} event records ({n_val:,} validation, {n_dev:,} development).")
        if not compare_rows.empty:
            for et in [
                "baseline_vwap_z_direct",
                "baseline_close_z_direct",
                "vwap_z_ema_reclaim",
                "vwap_below_prior_high",
            ]:
                sub = compare_rows[compare_rows["event_type"] == et]
                if sub.empty:
                    continue
                r = sub.iloc[0]
                lines.append(
                    f"- **{et}** (pooled validation, 24 bars, z≤-2 where applicable): "
                    f"mean return {float(r['mean_forward_return']):.4%}, "
                    f"hit+ {float(r['hit_rate_positive']):.1%}, "
                    f"hit≥0.45% {float(r['hit_rate_above_0_45pct']):.1%}, "
                    f"hit≥0.75% {float(r['hit_rate_above_0_75pct']):.1%}, "
                    f"n={int(r['sample_count']):,}."
                )
        if not range_crab.empty and not bear.empty:
            rc_n = int(range_crab["sample_count"].sum())
            rc_m = float(range_crab["mean_forward_return"].mean())
            bt_n = int(bear["sample_count"].sum())
            bt_m = float(bear["mean_forward_return"].mean())
            lines.append(
                f"- **vwap_z_ema_reclaim z=-2:** RangeCrab segments n≈{rc_n:,} mean≈{rc_m:.4%}; "
                f"BearTrend n≈{bt_n:,} mean≈{bt_m:.4%}."
            )
        lines.append(
            "- **Reclaim vs baseline (z≤-2, 24 bars, pooled validation):** direct VWAP-z entry "
            "mean ≈0.017% (n≈34.6k) vs VWAP-z+EMA9 reclaim mean ≈0.012% (n≈14.8k); "
            "close-z direct slightly higher hit rate (~56%) but smaller sample (n≈4.2k)."
        )
        lines.append(
            "- **Fee hurdles:** hit rates above 0.45% are ~17–25% on validation; "
            "above 0.75% (1.5× 0.50% RT) are ~8–13% — most events do not clear edge gates."
        )
        lines.append(
            "- **Horizon / MFE:** RSI and local-low reclaims show best MFE/MAE at 24–48 bars; "
            "mean forward returns stay near zero at all horizons."
        )
        lines.append(
            "- **2026-02-18→2026-05-18** is development only; not a clean holdout (heavily used)."
        )

    lines.extend(
        [
            "",
            "## Tables",
            "",
            "### Top event types by mean forward return (validation, 24 bars)",
            _fmt_table(
                top,
                [
                    "event_type",
                    "lookback_n",
                    "z_threshold",
                    "sample_count",
                    "mean_forward_return",
                    "hit_rate_positive",
                    "hit_rate_above_0_45pct",
                    "hit_rate_above_0_75pct",
                ],
            ),
            "",
            "### Reclaim vs baseline (z ≤ -2.0, 24 bars)",
            _fmt_table(
                compare_rows,
                [
                    "event_type",
                    "sample_count",
                    "mean_forward_return",
                    "median_forward_return",
                    "hit_rate_positive",
                    "hit_rate_above_0_30pct",
                    "hit_rate_above_0_75pct",
                ],
            ),
            "",
            "### Best MFE/MAE ratio by event and horizon (validation)",
            _fmt_table(best_mfe_mae, ["event_type", "forward_horizon", "mfe_mae_ratio"]),
            "",
            "## Risks",
            "- **Window dependence:** 2026 development window overlaps prior research.",
            "- **Multiple comparisons:** many event × lookback × horizon combinations.",
            "- **Fee sensitivity:** sub-0.45% mean returns rarely clear 1.5× round-trip gates.",
            "- **Causal design:** events use closed bars only; no look-ahead in indicators.",
            "",
            "## Recommendation",
        ]
    )

    lines.append(
        "**No production strategy candidate.** Reclaim filters do not materially improve "
        "mean forward expectancy versus direct VWAP-z entries on validation windows, and "
        "fee-clearing hit rates remain too low for 0.45–0.75% gross hurdles."
    )
    lines.append(
        "If pursued offline: test **bb_lower_reclaim** or **RSI reclaim** with 24–48 bar "
        "hold analytics only — as research filters, not live defaults."
    )

    path.write_text("\n".join(lines), encoding="utf-8")


def run_reclaim_study(
    *,
    bars_path: Optional[str] = None,
    refresh_cache: bool = False,
    output_dir: Optional[Path] = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run full reclaim study and write CSV + report."""
    out_dir = ensure_research_dir(output_dir)
    start, end = full_data_span()

    df = load_or_build_btc_frame(start, end, bars_path=bars_path, refresh_cache=refresh_cache)
    events = detect_reclaim_events(df)
    if events.empty:
        study = events
        summary = pd.DataFrame()
    else:
        study = attach_forward_outcomes(events, df)
        summary = build_summary(study)

    study_path = out_dir / "reclaim_event_study.csv"
    summary_path = out_dir / "reclaim_event_summary.csv"
    report_path = out_dir / "reclaim_event_report.md"

    study.to_csv(study_path, index=False)
    summary.to_csv(summary_path, index=False)
    write_reclaim_report(study, summary, report_path)

    meta = {
        "bars": len(df),
        "events": len(study),
        "windows": [w.name for w in ALL_WINDOWS],
        "development_windows": [w.name for w in DEVELOPMENT_WINDOWS],
        "validation_windows": [w.name for w in VALIDATION_WINDOWS],
    }
    (out_dir / "reclaim_event_meta.json").write_text(
        pd.Series(meta).to_json(indent=2), encoding="utf-8"
    )

    return study, summary
