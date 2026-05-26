#!/usr/bin/env python3
"""Select top-N configs from a walk-forward parameter_surface.csv."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


def main() -> None:
    parser = argparse.ArgumentParser(description="Export top configs from sweep run")
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--top-n", type=int, default=5)
    parser.add_argument("--min-trades", type=float, default=20.0)
    parser.add_argument("--min-max-drawdown-pct", type=float, default=-10.0)
    args = parser.parse_args()

    surface = pd.read_csv(Path(args.run_dir) / "parameter_surface.csv")
    grouped = (
        surface.groupby("params_json")
        .agg(
            mean_sharpe=("train_sharpe", "mean"),
            mean_trades=("train_trade_count", "mean"),
            mean_max_dd=("train_max_drawdown", "mean"),
        )
        .reset_index()
    )
    filtered = grouped[
        (grouped["mean_trades"] >= args.min_trades)
        & (grouped["mean_max_dd"] > args.min_max_drawdown_pct)
    ].sort_values("mean_sharpe", ascending=False)
    top = filtered.head(args.top_n)
    payload = [json.loads(row["params_json"]) for _, row in top.iterrows()]
    Path(args.output).write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Wrote {len(payload)} configs to {args.output}")


if __name__ == "__main__":
    main()
