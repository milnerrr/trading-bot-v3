#!/usr/bin/env python3
"""Analyse walk-forward parameter surface and rank promising configurations."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd


def _parse_params(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for _, row in df.iterrows():
        params = json.loads(row["params_json"])
        record = dict(row)
        for key, value in params.items():
            record[key] = value
        rows.append(record)
    return pd.DataFrame(rows)


def _marginal_effects(parsed: pd.DataFrame, metric_col: str) -> dict[str, list[dict[str, Any]]]:
    param_cols = [c for c in parsed.columns if c.startswith(("noise_boundary.", "position_sizing.", "risk_manager.", "vwap_exit.", "execution."))]
    effects: dict[str, list[dict[str, Any]]] = {}
    for col in param_cols:
        grouped = (
            parsed.groupby(col, dropna=False)[metric_col]
            .agg(["mean", "count"])
            .reset_index()
            .sort_values("mean", ascending=False)
        )
        effects[col] = [
            {"value": row[col], "mean_sharpe": round(float(row["mean"]), 4), "count": int(row["count"])}
            for _, row in grouped.iterrows()
        ]
    return effects


def _rank_combos(
    parsed: pd.DataFrame,
    metric_col: str,
    trade_col: str,
    min_trades: int,
    top_n: int,
) -> pd.DataFrame:
    grouped = (
        parsed.groupby("params_json")
        .agg(
            mean_sharpe=(metric_col, "mean"),
            mean_trades=(trade_col, "mean"),
            folds=("fold_id", "nunique"),
        )
        .reset_index()
    )
    filtered = grouped[grouped["mean_trades"] >= min_trades].copy()
    filtered = filtered.sort_values("mean_sharpe", ascending=False).head(top_n)
    filtered["params"] = filtered["params_json"].apply(json.loads)
    return filtered


def _identify_regions(parsed: pd.DataFrame, metric_col: str) -> dict[str, list[Any]]:
    median = float(parsed[metric_col].median())
    above = parsed[parsed[metric_col] >= median]
    param_cols = [c for c in parsed.columns if c.startswith(("noise_boundary.", "position_sizing.", "risk_manager.", "vwap_exit."))]
    regions: dict[str, list[Any]] = {}
    for col in param_cols:
        if col not in above.columns:
            continue
        top_values = (
            above.groupby(col, dropna=False)[metric_col]
            .mean()
            .sort_values(ascending=False)
            .head(3)
            .index.tolist()
        )
        regions[col] = top_values
    return regions


def _write_analysis_md(
    path: Path,
    run_dir: Path,
    aggregate: dict[str, Any],
    effects: dict[str, list[dict[str, Any]]],
    top_combos: pd.DataFrame,
    regions: dict[str, list[Any]],
) -> None:
    lines = [
        f"# Sweep analysis — {run_dir.name}",
        "",
        "## Walk-forward aggregate (adaptive OOS)",
        "",
        f"- Total return: {aggregate.get('total_return_pct', 'n/a')}%",
        f"- Sharpe: {aggregate.get('sharpe', 'n/a')}",
        f"- Max drawdown: {aggregate.get('max_drawdown_pct', 'n/a')}%",
        f"- Total trades: {aggregate.get('total_trades', 'n/a')}",
        "",
        "## Marginal lever effects (mean train Sharpe by value)",
        "",
    ]
    for lever, values in sorted(effects.items()):
        lines.append(f"### `{lever}`")
        lines.append("")
        lines.append("| Value | Mean train Sharpe | Count |")
        lines.append("|---|---:|---:|")
        for item in values:
            lines.append(f"| {item['value']} | {item['mean_sharpe']} | {item['count']} |")
        lines.append("")

    lines.extend(["## Suggested fine-sweep grid", ""])
    for lever, values in sorted(regions.items()):
        if values:
            lines.append(f"- `{lever}`: tighten to {values}")
    lines.append("")

    lines.extend(["## Top parameter combinations (mean train Sharpe)", ""])
    if top_combos.empty:
        lines.append("_No combinations met the trade-count floor._")
    else:
        for idx, row in top_combos.iterrows():
            lines.append(f"### Rank {idx + 1}")
            lines.append("")
            lines.append(f"- Mean train Sharpe: {row['mean_sharpe']:.4f}")
            lines.append(f"- Mean train trades: {row['mean_trades']:.1f}")
            lines.append(f"- Folds seen: {int(row['folds'])}")
            lines.append(f"- Params: `{json.dumps(row['params'], sort_keys=True)}`")
            lines.append("")

    lines.extend(["## Best-performing regions (Sharpe >= median)", ""])
    for lever, values in sorted(regions.items()):
        lines.append(f"- `{lever}`: {values}")
    lines.append("")

    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyse walk-forward sweep output")
    parser.add_argument("--run-dir", required=True, help="Path to output/backtests/<run_id>/")
    parser.add_argument("--output", default=None, help="Path for analysis.md (default: <run-dir>/analysis.md)")
    parser.add_argument("--top-n", type=int, default=20)
    parser.add_argument("--min-trades", type=int, default=20)
    parser.add_argument("--export-top-configs", default=None, help="Optional JSON path for top configs")
    args = parser.parse_args()

    run_dir = Path(args.run_dir)
    surface = pd.read_csv(run_dir / "parameter_surface.csv")
    aggregate = json.loads((run_dir / "aggregate_metrics.json").read_text(encoding="utf-8"))
    oos = aggregate.get("out_of_sample", aggregate)

    parsed = _parse_params(surface)
    metric_col = "train_sharpe"
    trade_col = "train_trade_count"
    effects = _marginal_effects(parsed, metric_col)
    top_combos = _rank_combos(parsed, metric_col, trade_col, args.min_trades, args.top_n)
    regions = _identify_regions(parsed, metric_col)

    analysis_path = Path(args.output) if args.output else run_dir / "analysis.md"
    _write_analysis_md(analysis_path, run_dir, oos, effects, top_combos, regions)
    print(f"Wrote {analysis_path}")

    if args.export_top_configs:
        export_path = Path(args.export_top_configs)
        export_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "source_run": run_dir.name,
            "configs": [
                {
                    "config_id": f"cfg_{idx:03d}",
                    "mean_train_sharpe": float(row["mean_sharpe"]),
                    "params": row["params"],
                }
                for idx, row in top_combos.reset_index(drop=True).iterrows()
            ],
        }
        export_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"Exported top configs to {export_path}")


if __name__ == "__main__":
    main()
