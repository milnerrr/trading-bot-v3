#!/usr/bin/env python3
"""BTC/USD trend pullback continuation event study (research only)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import List

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.research.event_study_common import (  # noqa: E402
    FORWARD_HORIZONS,
    MIN_WARMUP,
    RESEARCH_DIR,
    collect_events,
    compute_feature_frame,
    load_btc_5m_bars,
    load_or_build_fast_regime,
    regime_breakdown,
    segment_pullback_row,
    slice_window,
    summarize_events,
    write_research_report,
)
from scripts.research.study_windows import FEE_SCENARIOS, WINDOW_DEFS  # noqa: E402
from scripts.research.trend_pullback_events import PULLBACK_DETECTORS  # noqa: E402

OUT_DIR = RESEARCH_DIR
PREFIX = "trend_pullback"


def _interpret(summary: pd.DataFrame, detail: pd.DataFrame) -> tuple[list[str], str]:
    findings: List[str] = []
    if summary.empty:
        return ["No events in any window — check cache and date coverage."], (
            "Do not promote to strategy until data and samples are available."
        )

    h12 = summary[summary["horizon_bars"] == 12] if "horizon_bars" in summary.columns else summary
    pull = h12[h12["is_baseline"] == False]  # noqa: E712
    base = h12[h12["is_baseline"] == True]  # noqa: E712

    if not pull.empty and not base.empty:
        p = float(pull["mean_forward_return"].mean())
        b = float(base["mean_forward_return"].mean())
        findings.append(
            f"Across windows at 12 bars: pullback mean forward return {p:.4%} vs "
            f"breakout baselines {b:.4%} ({'pullback higher' if p > b else 'breakouts higher or similar'}).",
        )

    if not pull.empty and "anchor" in pull.columns:
        by_a = pull.groupby("anchor", dropna=False)["mean_forward_return"].mean()
        best = by_a.idxmax()
        findings.append(f"Best anchor by mean 12-bar return: {best} ({float(by_a.max()):.4%}).")

    if not pull.empty and "pullback_def" in pull.columns:
        reclaim = pull[pull["pullback_def"] == "close_below_reclaim"]
        touch = pull[pull["pullback_def"].isin(["0.25atr", "0.50atr"])]
        if not reclaim.empty and not touch.empty:
            findings.append(
                f"Reclaim confirmation 12-bar return {float(reclaim['mean_forward_return'].mean()):.4%} "
                f"vs touch-only {float(touch['mean_forward_return'].mean()):.4%}.",
            )

    n_events = len(detail.groupby(["window_id", "event_type", "timestamp"])) if not detail.empty else 0
    findings.append(f"Unique events (all horizons): ~{n_events}.")

    val = summary[summary["window_kind"] == "validation"] if "window_kind" in summary.columns else pd.DataFrame()
    dev = summary[summary["window_kind"] == "development"] if "window_kind" in summary.columns else pd.DataFrame()
    if not val.empty and not dev.empty:
        findings.append(
            f"Validation 12-bar mean return {float(val['mean_forward_return'].mean()):.4%} vs "
            f"development {float(dev['mean_forward_return'].mean()):.4%} (window dependence check).",
        )

    fee_col = "fee_clear_rate_rt_0.0050"
    if fee_col in h12.columns:
        findings.append(
            f"At 0.50% round-trip gate, {float(h12[fee_col].mean()):.1%} of grouped cells clear MFE×1.5.",
        )

    rec = (
        "Not a strategy candidate yet — use validation windows and fee_clear rates before any "
        "live entry change. If validated, prefer the top anchor/reclaim combo from dev windows "
        "and re-test on val_2024_q2 / val_2025_q2 before implementing a discrete pullback entry."
    )
    if not pull.empty:
        top = pull.sort_values("mean_forward_return", ascending=False).iloc[0]
        if float(top.get("mean_forward_return", 0)) > 0 and int(top.get("sample_count", 0)) >= 30:
            rec = (
                f"Conditional candidate: {top.get('event_type')} / {top.get('pullback_def')} / "
                f"anchor={top.get('anchor')} in BullTrend — implement as event-triggered long only "
                f"after validation-window confirmation and fee gate at production taker fee."
            )
    return findings, rec


def main() -> int:
    parser = argparse.ArgumentParser(description="Trend pullback event study")
    parser.add_argument("--synthetic", action="store_true", help="Test data only")
    parser.add_argument("--refresh-cache", action="store_true")
    args = parser.parse_args()

    if args.synthetic:
        from scripts.research.event_study_common import synthetic_btc_bars  # noqa: E402

        bars = synthetic_btc_bars(n=35_000)
        windows = [("synthetic_dev", "development", "2024-01-01", "2024-04-30")]
    else:
        bars = load_btc_5m_bars(refresh_cache=args.refresh_cache)
        windows = WINDOW_DEFS

    feats = compute_feature_frame(bars)
    active, _raw = load_or_build_fast_regime(bars, refresh=args.refresh_cache and not args.synthetic)
    feats["fast_regime"] = active.reindex(feats.index).values

    all_rows: List[dict] = []
    for window_id, window_kind, start, end in windows:
        win_feats = slice_window(feats, start, end)
        if len(win_feats) < MIN_WARMUP + max(FORWARD_HORIZONS) + 5:
            print(f"skip {window_id}: insufficient bars ({len(win_feats)})")
            continue
        rows = collect_events(
            win_feats,
            PULLBACK_DETECTORS,
            window_id=window_id,
            window_kind=window_kind,
            segment_fn=segment_pullback_row,
        )
        print(f"{window_id}: {len(rows)} detail rows")
        all_rows.extend(rows)

    detail_df = pd.DataFrame(all_rows)
    detail_path = OUT_DIR / f"{PREFIX}_event_study.csv"
    detail_df.to_csv(detail_path, index=False)

    group_keys = [
        "window_id",
        "window_kind",
        "event_type",
        "event_subtype",
        "pullback_def",
        "anchor",
        "lookback_bars",
        "horizon_bars",
        "is_baseline",
        "fast_regime",
        "ema50_slope_bucket",
        "vwap_slope_bucket",
        "atr_expansion_bucket",
        "pullback_depth_bucket",
        "volume_pct_bucket",
    ]
    summary = summarize_events(all_rows, group_keys)
    summary_path = OUT_DIR / f"{PREFIX}_event_summary.csv"
    summary.to_csv(summary_path, index=False)

    regime_path = OUT_DIR / f"{PREFIX}_regime_breakdown.json"
    regime_path.write_text(
        json.dumps(regime_breakdown(all_rows), indent=2),
        encoding="utf-8",
    )

    fee_desc = "; ".join(
        f"taker={f.taker_fee:.4f} RT={f.round_trip:.4f} gate={f.edge_gate_1_5x:.4f}"
        for f in FEE_SCENARIOS
    )
    findings, recommendation = _interpret(summary, detail_df)
    write_research_report(
        OUT_DIR / f"{PREFIX}_event_report.md",
        topic="Trend pullback continuation (BTC/USD 5m)",
        question=(
            "Do buying pullbacks inside BullTrend (and related continuation setups) show better "
            "forward expectancy than EMA-cross or N-bar high breakout entries?"
        ),
        method=(
            f"BTC/USD 5m bars cached at `data/research/cache/`. FastRegime active series precomputed "
            f"(ADX/ATR/VWAP rules + 3-bar persistence). Windows: "
            f"{', '.join(w[0] for w in WINDOW_DEFS)}. "
            f"Horizons: {list(FORWARD_HORIZONS)} bars. Fee scenarios: {fee_desc}. "
            "Events: BullTrend EMA21/VWAP touch, EMA50→EMA21 green close, VWAP ATR reclaim, "
            "RSI 40–55 turn-up, 3-bar pullback bullish close, EMA21/VWAP close reclaim; baselines: "
            "EMA9/21 cross and N-bar high breakout. No HMM overlay. Entry at event bar close."
        ),
        outputs=[
            str(detail_path.relative_to(REPO_ROOT)),
            str(summary_path.relative_to(REPO_ROOT)),
            str(regime_path.relative_to(REPO_ROOT)),
        ],
        findings=findings,
        risks=[
            "2026-02-18–2026-05-18 is development-only (already used in tuning); not a clean holdout.",
            "Event cooldown (3 bars) and overlapping windows may under-count independent samples.",
            "MFE fee-clear uses max excursion in horizon, not realized fill — optimistic vs live.",
            "BullTrend persistence may lag fast reversals; segment by regime is still required.",
        ],
        recommendation=recommendation,
        summary=summary,
        regime_json_path=regime_path,
    )
    print(f"Wrote {len(all_rows)} rows -> {OUT_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
