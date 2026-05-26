#!/usr/bin/env python3
"""Run a fixed-parameter backtest over a single date window (no walk-forward)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import pandas as pd

from src.backtest.backtest_broker import BacktestBroker
from src.backtest.backtest_clock import BacktestClock
from src.backtest.backtest_data_provider import BacktestDataProvider
from src.backtest.backtest_executor import BacktestExecutor
from src.backtest.backtest_order_manager import BacktestOrderManager
from src.backtest.event_replay import EventReplayEngine
from src.backtest.metrics import MetricsCalculator
from src.backtest.parameter_grid import ParameterGrid
from src.risk.risk_manager import RiskManager
from src.strategy.noise_boundary import NoiseBoundaryCalculator
from src.strategy.signal_engine import SignalEngine
from src.strategy.vwap import VWAPCalculator


def _load_json(path: str) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _build_replay_stack(
    data_provider: BacktestDataProvider,
    strategy_config: dict[str, Any],
    backtest_config: dict[str, Any],
    run_id: str,
) -> EventReplayEngine:
    noise_cfg = strategy_config.get("noise_boundary", {})
    noise_calc = NoiseBoundaryCalculator(
        lookback_days=int(noise_cfg.get("lookback_days", 14)),
        gap_adjustment_enabled=bool(noise_cfg.get("gap_adjustment_enabled", True)),
    )
    vwap_calc = VWAPCalculator()
    run_cfg = backtest_config["run"]
    initial_equity = float(run_cfg.get("initial_equity", 25_000.0))
    strategy_config["symbol"] = run_cfg["symbol"]
    broker = BacktestBroker(initial_equity, backtest_config)
    order_manager = BacktestOrderManager(broker, backtest_config)
    risk_manager = RiskManager(strategy_config, broker, order_manager, notifier=None)
    executor = BacktestExecutor(broker, order_manager, risk_manager, strategy_config)
    executor.set_context(run_id=run_id, fold_id=0, window_type="validation", params_hash="fixed")
    signal_engine = SignalEngine(noise_calc, vwap_calc, risk_manager, executor, strategy_config, notifier=None)
    return EventReplayEngine(
        data_provider=data_provider,
        signal_engine=signal_engine,
        executor=executor,
        risk_manager=risk_manager,
        clock=BacktestClock(),
        config=strategy_config,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Run fixed-config SPY backtest over one window")
    parser.add_argument("--strategy-config", default="config/strategy_config.json")
    parser.add_argument("--backtest-config", default="config/backtest_config.json")
    parser.add_argument(
        "--param-overrides",
        default="{}",
        help="JSON dotted-path overrides, or a JSON list (use with --config-index)",
    )
    parser.add_argument(
        "--config-index",
        type=int,
        default=None,
        help="Index into param-overrides when it is a JSON list (e.g. top5.json)",
    )
    parser.add_argument("--start", required=True, help="Window start YYYY-MM-DD")
    parser.add_argument("--end", required=True, help="Window end YYYY-MM-DD")
    parser.add_argument("--output-dir", required=True, help="Output directory for artifacts")
    args = parser.parse_args()

    try:
        base_strategy = _load_json(args.strategy_config)
        backtest_config = _load_json(args.backtest_config)
        overrides_raw = json.loads(args.param_overrides)
        if isinstance(overrides_raw, list):
            if args.config_index is None:
                print("param-overrides is a list; pass --config-index", file=sys.stderr)
                return 1
            overrides = overrides_raw[int(args.config_index)]
        elif isinstance(overrides_raw, dict) and "configs" in overrides_raw:
            idx = 0 if args.config_index is None else int(args.config_index)
            overrides = overrides_raw["configs"][idx].get("params", overrides_raw["configs"][idx])
        else:
            overrides = overrides_raw
    except Exception as exc:
        print(f"Config parse failed: {exc}", file=sys.stderr)
        return 1

    merged_strategy = ParameterGrid({}).merge_with_base_config(base_strategy, overrides)
    data_provider = BacktestDataProvider(backtest_config)
    try:
        data_provider.load_data()
    except Exception as exc:
        print(f"Data load failed: {exc}", file=sys.stderr)
        return 2

    replay = _build_replay_stack(data_provider, merged_strategy, backtest_config, run_id="fixed_validation")
    start_date = pd.Timestamp(args.start).date()
    end_date = pd.Timestamp(args.end).date()
    period_result = replay.run_period(start_date, end_date, overrides)

    trades = pd.DataFrame(period_result["trade_log"])
    daily_equity = pd.DataFrame(period_result["daily_equity"])
    metrics_calc = MetricsCalculator()
    fold_metrics = metrics_calc.calculate_fold_metrics(trades, daily_equity, start_date, end_date)
    metrics = {
        "start": args.start,
        "end": args.end,
        "param_overrides": overrides,
        "total_return_pct": fold_metrics["total_return"],
        "sharpe": fold_metrics["sharpe"],
        "sortino": fold_metrics["sortino"],
        "max_drawdown_pct": fold_metrics["max_drawdown"],
        "profit_factor": fold_metrics["profit_factor"],
        "win_rate_pct": fold_metrics["win_rate"],
        "total_trades": fold_metrics["total_trades"],
    }

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    trades.to_csv(output_dir / "trades.csv", index=False)
    daily_equity.to_csv(output_dir / "daily_equity.csv", index=False)
    (output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"Validation run complete: {output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
