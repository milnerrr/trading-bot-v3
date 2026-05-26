#!/usr/bin/env python3
"""Run fixed-config validation for top configs across benchmark windows."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(description="Batch validation runner")
    parser.add_argument("--configs", required=True, help="JSON file with top configs from analyse_sweep")
    parser.add_argument("--windows", default="docs/backtesting/configs/benchmark_windows.json")
    parser.add_argument("--validation-root", default="output/validation")
    parser.add_argument("--backtest-config", default="config/backtest_config.json")
    parser.add_argument("--limit-configs", type=int, default=5)
    args = parser.parse_args()

    configs_payload = json.loads(Path(args.configs).read_text(encoding="utf-8"))
    windows = json.loads(Path(args.windows).read_text(encoding="utf-8"))["windows"]
    configs = configs_payload["configs"][: args.limit_configs]

    for cfg in configs:
        config_id = cfg["config_id"]
        params_json = json.dumps(cfg["params"], sort_keys=True)
        for window_id, spec in windows.items():
            output_dir = Path(args.validation_root) / config_id / window_id
            if (output_dir / "metrics.json").exists():
                print(f"Skipping existing {output_dir}")
                continue
            command = [
                sys.executable,
                "scripts/run_fixed_config_backtest.py",
                "--backtest-config",
                args.backtest_config,
                "--param-overrides",
                params_json,
                "--start",
                spec["start"],
                "--end",
                spec["end"],
                "--output-dir",
                str(output_dir),
            ]
            print(f"Running {config_id} / {window_id}")
            subprocess.run(command, check=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
