#!/usr/bin/env python3
"""Build FINAL_REPORT.md from multi-window validation runs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import pandas as pd


def _load_benchmark(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))["windows"]


def _collect_rows(validation_dir: Path, benchmark: dict[str, Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for config_dir in sorted(p for p in validation_dir.iterdir() if p.is_dir() and p.name.startswith("cfg_")):
        for window_dir in sorted(config_dir.iterdir()):
            metrics_path = window_dir / "metrics.json"
            if not metrics_path.exists():
                continue
            metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
            window_id = window_dir.name
            bh = benchmark[window_id]
            passes = (
                metrics["total_return_pct"] > bh["total_return_pct"]
                and metrics["sharpe"] > bh["sharpe"]
                and metrics["max_drawdown_pct"] > bh["max_drawdown_pct"]
                and metrics["total_trades"] >= 20
            )
            rows.append(
                {
                    "config_id": config_dir.name,
                    "window_id": window_id,
                    "strat_return_pct": metrics["total_return_pct"],
                    "bh_return_pct": bh["total_return_pct"],
                    "strat_sharpe": metrics["sharpe"],
                    "bh_sharpe": bh["sharpe"],
                    "strat_max_dd_pct": metrics["max_drawdown_pct"],
                    "bh_max_dd_pct": bh["max_drawdown_pct"],
                    "strat_trades": metrics["total_trades"],
                    "passes_gate": passes,
                    "params": metrics.get("param_overrides", {}),
                }
            )
    return rows


def _rank_configs(rows: list[dict[str, Any]]) -> pd.DataFrame:
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    summary = (
        df.groupby("config_id")
        .agg(
            windows_passed=("passes_gate", "sum"),
            mean_sharpe=("strat_sharpe", "mean"),
            params=("params", "first"),
        )
        .reset_index()
        .sort_values(["windows_passed", "mean_sharpe"], ascending=[False, False])
    )
    return summary


def _plot_equity(config_dir: Path, window_id: str, daily_bars: pd.DataFrame, output_path: Path) -> None:
    window_dir = config_dir / window_id
    metrics = json.loads((window_dir / "metrics.json").read_text(encoding="utf-8"))
    equity = pd.read_csv(window_dir / "daily_equity.csv")
    equity["date"] = pd.to_datetime(equity["date"])
    start, end = metrics["start"], metrics["end"]
    bh = daily_bars.loc[start:end].copy()
    bh["date"] = pd.to_datetime(bh.index)
    bh_norm = bh["close"] / bh["close"].iloc[0]
    strat_norm = equity["end_equity"] / equity["end_equity"].iloc[0]

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(bh["date"], bh_norm, label="SPY buy-and-hold", linewidth=1.5)
    ax.plot(equity["date"], strat_norm, label="Strategy", linewidth=1.5)
    ax.set_title(f"{config_dir.name} — {window_id}")
    ax.set_ylabel("Normalised equity")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=120)
    plt.close(fig)


def _write_report(
    output_path: Path,
    rows: list[dict[str, Any]],
    ranking: pd.DataFrame,
    benchmark: dict[str, Any],
    plot_paths: dict[str, list[str]],
) -> None:
    winner = None
    if not ranking.empty and int(ranking.iloc[0]["windows_passed"]) >= 3:
        winner = ranking.iloc[0]["config_id"]

    lines = ["# Backtest Sweep — Final Validation Report", ""]
    if winner:
        winner_params = ranking.iloc[0]["params"]
        lines.extend(
            [
                "## Executive summary",
                "",
                f"**Winner:** `{winner}` passes the acceptance gate on "
                f"{int(ranking.iloc[0]['windows_passed'])} of 4 benchmark windows.",
                "",
                "Recommended parameter overrides for `config/strategy_config.json`:",
                "",
                "```json",
                json.dumps(winner_params, indent=2, sort_keys=True),
                "```",
                "",
            ]
        )
    else:
        top_passes = int(ranking.iloc[0]["windows_passed"]) if not ranking.empty else 0
        lines.extend(
            [
                "## Executive summary",
                "",
                "**No configuration beat SPY buy-and-hold on ≥ 3 of 4 windows.**",
                f"The best candidate passed {top_passes} window(s).",
                "",
            ]
        )

    lines.extend(["## Full comparison table", ""])
    lines.append(
        "| config_id | window_id | strat_return_pct | bh_return_pct | strat_sharpe | bh_sharpe | "
        "strat_max_dd_pct | bh_max_dd_pct | strat_trades | passes_gate |"
    )
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---|")
    for row in rows:
        lines.append(
            f"| {row['config_id']} | {row['window_id']} | {row['strat_return_pct']:.2f} | "
            f"{row['bh_return_pct']:.2f} | {row['strat_sharpe']:.2f} | {row['bh_sharpe']:.2f} | "
            f"{row['strat_max_dd_pct']:.2f} | {row['bh_max_dd_pct']:.2f} | {row['strat_trades']} | "
            f"{row['passes_gate']} |"
        )
    lines.append("")

    lines.extend(["## Config ranking", ""])
    if ranking.empty:
        lines.append("_No validation runs found._")
    else:
        for _, row in ranking.iterrows():
            lines.append(
                f"- `{row['config_id']}`: {int(row['windows_passed'])}/4 windows passed, "
                f"mean Sharpe {row['mean_sharpe']:.3f}"
            )
        lines.append("")

    if winner and plot_paths.get(winner):
        lines.extend(["## Equity curves (winner)", ""])
        for rel_path in plot_paths[winner]:
            lines.append(f"![equity curve]({rel_path})")
            lines.append("")

    if winner:
        failed = [r for r in rows if r["config_id"] == winner and not r["passes_gate"]]
        if failed:
            lines.extend(["## Failure modes", ""])
            for row in failed:
                reasons = []
                if row["strat_return_pct"] <= row["bh_return_pct"]:
                    reasons.append(
                        f"return lagged B&H by {row['bh_return_pct'] - row['strat_return_pct']:.2f} pp"
                    )
                if row["strat_sharpe"] <= row["bh_sharpe"]:
                    reasons.append(f"Sharpe below B&H ({row['strat_sharpe']:.2f} vs {row['bh_sharpe']:.2f})")
                if row["strat_max_dd_pct"] <= row["bh_max_dd_pct"]:
                    reasons.append(
                        f"drawdown worse than B&H ({row['strat_max_dd_pct']:.2f}% vs {row['bh_max_dd_pct']:.2f}%)"
                    )
                if row["strat_trades"] < 20:
                    reasons.append(f"trade count {row['strat_trades']} < 20")
                lines.append(f"- **{row['window_id']}**: {'; '.join(reasons)}")
            lines.append("")

    lines.extend(["## Buy-and-hold reference", ""])
    for window_id, bh in benchmark.items():
        lines.append(
            f"- `{window_id}` ({bh['start']} → {bh['end']}): "
            f"return {bh['total_return_pct']:.2f}%, Sharpe {bh['sharpe']:.2f}, "
            f"max DD {bh['max_drawdown_pct']:.2f}%"
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build validation final report")
    parser.add_argument("--validation-dir", default="output/validation")
    parser.add_argument("--benchmark-file", default="output/benchmarks/buy_and_hold_by_window.json")
    parser.add_argument("--daily-bars", default="data/raw/spy_daily.parquet")
    parser.add_argument("--output", default="output/validation/FINAL_REPORT.md")
    args = parser.parse_args()

    validation_dir = Path(args.validation_dir)
    benchmark = _load_benchmark(Path(args.benchmark_file))
    rows = _collect_rows(validation_dir, benchmark)
    ranking = _rank_configs(rows)

    daily = pd.read_parquet(args.daily_bars)
    if "date" in daily.columns:
        daily["date"] = pd.to_datetime(daily["date"])
        daily = daily.set_index("date")
    daily = daily.sort_index()

    plot_paths: dict[str, list[str]] = {}
    winner = ranking.iloc[0]["config_id"] if not ranking.empty else None
    if winner:
        config_dir = validation_dir / winner
        plot_paths[winner] = []
        for window_id in benchmark:
            rel = f"{winner}/{window_id}_equity.png"
            _plot_equity(config_dir, window_id, daily, validation_dir / rel)
            plot_paths[winner].append(rel)

    _write_report(Path(args.output), rows, ranking, benchmark, plot_paths)
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
