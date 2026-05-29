#!/usr/bin/env python3
"""CLI runner for walk-forward backtest runs."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pandas as pd

_REPO_ROOT = str(Path(__file__).resolve().parents[1])


if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from src.backtest.backtest_data_provider import BacktestDataProvider
from src.backtest.report_writer import ReportWriter
from src.backtest.walk_forward import WalkForwardEngine


EXIT_SUCCESS = 0
EXIT_CONFIG_VALIDATION = 1
EXIT_DATA_VALIDATION = 2
EXIT_NO_VALID_FOLDS = 3
EXIT_ALL_PARAMS_REJECTED = 4
EXIT_RUNTIME_ERROR = 5


def _load_json(path: str) -> dict[str, Any]:
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")
    with file_path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _validate_backtest_config(config: dict[str, Any]) -> None:
    required_sections = [
        "run",
        "data",
        "walk_forward",
        "parameter_grid",
        "execution_model",
        "risk_simulation",
        "outputs",
    ]
    missing = [section for section in required_sections if section not in config]
    if missing:
        raise ValueError(f"Backtest config missing sections: {', '.join(missing)}")


def _folds_to_df(folds) -> pd.DataFrame:
    rows = []
    for fold in folds:
        rows.append(
            {
                "fold_id": fold.fold_id,
                "train_start": fold.train_start.isoformat(),
                "train_end": fold.train_end.isoformat(),
                "purge_start": fold.purge_start.isoformat(),
                "purge_end": fold.purge_end.isoformat(),
                "test_start": fold.test_start.isoformat(),
                "test_end": fold.test_end.isoformat(),
            }
        )
    return pd.DataFrame(rows)


def _maybe_download_data(backtest_config: dict[str, Any], force_redownload: bool) -> None:
    data_cfg = backtest_config.get("data", {})
    minute_path = Path(data_cfg.get("minute_bar_path", "data/raw/spy_1min.parquet"))
    daily_path = Path(data_cfg.get("daily_bar_path", "data/raw/spy_daily.parquet"))
    vix_path = Path(data_cfg.get("vix_daily_path", "data/raw/vix_daily.parquet"))
    if not force_redownload and minute_path.exists() and daily_path.exists() and vix_path.exists():
        return
    run_cfg = backtest_config["run"]
    feed = data_cfg.get("feed", "sip")
    raw_dir = minute_path.parent
    command = [
        sys.executable,
        "scripts/download_backtest_data.py",
        "--start",
        run_cfg["start_date"],
        "--end",
        run_cfg["end_date"],
        "--feed",
        str(feed),
        "--raw-dir",
        str(raw_dir),
    ]
    subprocess.run(command, check=True)


def cli() -> int:
    parser = argparse.ArgumentParser(description="Run SPY walk-forward backtest")
    parser.add_argument("--strategy-config", default="config/strategy_config.json")
    parser.add_argument("--backtest-config", default="config/backtest_config.json")
    parser.add_argument("--start", default=None, help="Override start date YYYY-MM-DD")
    parser.add_argument("--end", default=None, help="Override end date YYYY-MM-DD")
    parser.add_argument("--run-name", default=None, help="Override run name")
    parser.add_argument("--download-data", action="store_true")
    parser.add_argument("--force-redownload", action="store_true")
    parser.add_argument("--fold-limit", type=int, default=None)
    parser.add_argument("--params-limit", type=int, default=None)
    parser.add_argument("--slippage-bps", type=float, default=None)
    parser.add_argument("--no-shorts", action="store_true")
    parser.add_argument("--parity-mode", action="store_true")
    parser.add_argument("--debug-trace", action="store_true")
    args = parser.parse_args()

    try:
        strategy_config = _load_json(args.strategy_config)
        backtest_config = _load_json(args.backtest_config)
        _validate_backtest_config(backtest_config)
    except Exception as exc:
        print(f"Config validation failed: {exc}", file=sys.stderr)
        return EXIT_CONFIG_VALIDATION

    run_cfg = backtest_config["run"]
    if args.start:
        run_cfg["start_date"] = args.start
    if args.end:
        run_cfg["end_date"] = args.end
    if args.run_name:
        run_cfg["run_name"] = args.run_name
    if args.slippage_bps is not None:
        backtest_config["execution_model"]["slippage_bps_per_side"] = args.slippage_bps
    if args.no_shorts:
        run_cfg["allow_short"] = False
    backtest_config.setdefault("_runtime", {})
    backtest_config["_runtime"]["fold_limit"] = args.fold_limit
    backtest_config["_runtime"]["params_limit"] = args.params_limit

    if args.download_data or args.force_redownload or backtest_config["data"].get("force_redownload", False):
        try:
            _maybe_download_data(backtest_config, force_redownload=bool(args.force_redownload))
        except Exception as exc:
            print(f"Data download failed: {exc}", file=sys.stderr)
            return EXIT_DATA_VALIDATION

    try:
        data_provider = BacktestDataProvider(backtest_config)
        data_provider.load_data()
    except Exception as exc:
        print(f"Data validation failed: {exc}", file=sys.stderr)
        return EXIT_DATA_VALIDATION

    try:
        engine = WalkForwardEngine(data_provider, strategy_config, backtest_config)
        result = engine.run()
    except RuntimeError as exc:
        if "No valid walk-forward folds" in str(exc):
            print(str(exc), file=sys.stderr)
            return EXIT_NO_VALID_FOLDS
        print(f"Runtime error: {exc}", file=sys.stderr)
        return EXIT_RUNTIME_ERROR
    except Exception as exc:
        print(f"Runtime error: {exc}", file=sys.stderr)
        return EXIT_RUNTIME_ERROR

    if not result.selected_params_by_fold:
        print("All parameter sets rejected across folds", file=sys.stderr)
        return EXIT_ALL_PARAMS_REJECTED

    out_cfg = backtest_config.get("outputs", {})
    writer = ReportWriter(out_cfg.get("output_root", "output/backtests"))
    folds_df = _folds_to_df(result.folds)
    payload = {
        "run_config": {"strategy_config": strategy_config, "backtest_config": backtest_config},
        "walk_forward_folds": folds_df,
        "selected_params_by_fold": pd.DataFrame(result.selected_params_by_fold),
        "parameter_surface": pd.DataFrame(result.parameter_surface),
        "trades": result.trades,
        "vwap_diagnostic": result.vwap_diagnostic,
        "daily_equity": result.daily_equity,
        "fold_metrics": result.fold_metrics,
        "aggregate_metrics": {
            "run_id": engine.run_id,
            "strategy": "SPY Noise Boundary with VWAP Exit",
            "out_of_sample": result.aggregate_metrics,
            "in_sample": {},
            "walk_forward": {
                "fold_count": len(result.folds),
                "train_months": backtest_config["walk_forward"]["train_months"],
                "test_months": backtest_config["walk_forward"]["test_months"],
                "step_months": backtest_config["walk_forward"]["step_months"],
                "purge_days": backtest_config["walk_forward"].get("purge_days_between_train_test", 1),
            },
        },
    }
    run_dir = writer.write(engine.run_id, payload)
    print(f"Run complete: {engine.run_id}")
    print(f"Output directory: {run_dir}")
    return EXIT_SUCCESS


if __name__ == "__main__":
    raise SystemExit(cli())
