#!/usr/bin/env python3
"""Build fine_sweep_config.json from coarse sweep analysis regions."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd


def _parse_params(surface: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for _, row in surface.iterrows():
        params = json.loads(row["params_json"])
        record = dict(row)
        for key, value in params.items():
            record[key] = value
        rows.append(record)
    return pd.DataFrame(rows)


def _top_values(parsed: pd.DataFrame, col: str, n: int = 3) -> list[Any]:
    if col not in parsed.columns:
        return []
    return (
        parsed.groupby(col, dropna=False)["train_sharpe"]
        .mean()
        .sort_values(ascending=False)
        .head(n)
        .index.tolist()
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate fine sweep config from coarse results")
    parser.add_argument("--coarse-run-dir", required=True)
    parser.add_argument("--template", default="docs/backtesting/configs/fine_sweep_config.template.json")
    parser.add_argument("--output", default="docs/backtesting/configs/fine_sweep_config.json")
    args = parser.parse_args()

    run_dir = Path(args.coarse_run_dir)
    parsed = _parse_params(pd.read_csv(run_dir / "parameter_surface.csv"))

    lookback = _top_values(parsed, "noise_boundary.lookback_days", 4) or [12, 14, 16, 18]
    vol_pct = _top_values(parsed, "position_sizing.target_daily_vol_pct", 3) or [2.0, 3.5, 5.0]
    max_pos = _top_values(parsed, "position_sizing.max_position_pct_of_equity", 3) or [0.03, 0.04, 0.05]
    daily_loss = _top_values(parsed, "risk_manager.max_daily_loss_pct", 3) or [1.5, 2.0, 2.5]
    hard_stop = _top_values(parsed, "risk_manager.hard_stop_pct", 4) or [0.75, 1.0, 1.25, 1.5]

    template = json.loads(Path(args.template).read_text(encoding="utf-8"))
    template["run"]["start_date"] = "2022-01-01"
    template["run"]["initial_equity"] = 2000.0
    template["walk_forward"]["min_train_trades"] = 15
    template["parameter_grid"] = {
        "noise_boundary.lookback_days": lookback,
        "position_sizing.target_daily_vol_pct": vol_pct,
        "position_sizing.max_position_pct_of_equity": max_pos,
        "risk_manager.max_daily_loss_pct": daily_loss,
        "risk_manager.hard_stop_pct": hard_stop,
        "risk_manager.vix_elevated_threshold": [30, 40, 50],
        "risk_manager.vix_elevated_size_multiplier": [0.5, 1.0, 1.5],
        "risk_manager.max_vix_regime_entry": [40, 60, 80],
        "vwap_exit.vwap_as_trailing_floor_for_longs": [True, False],
        "vwap_exit.vwap_as_trailing_ceiling_for_shorts": [True, False],
    }
    del template["_comment"]
    if "_REPLACE_ME" in template.get("parameter_grid", {}):
        del template["parameter_grid"]["_REPLACE_ME"]

    Path(args.output).write_text(json.dumps(template, indent=2), encoding="utf-8")
    combos = 1
    for values in template["parameter_grid"].values():
        combos *= len(values)
    print(f"Wrote {args.output} ({combos} combinations)")


if __name__ == "__main__":
    main()
