#!/usr/bin/env python3
"""CLI runner for backtest/live parity replay checks."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from src.backtest.backtest_broker import BacktestBroker
from src.backtest.backtest_clock import BacktestClock
from src.backtest.backtest_data_provider import BacktestDataProvider
from src.backtest.backtest_executor import BacktestExecutor
from src.backtest.backtest_order_manager import BacktestOrderManager
from src.backtest.event_replay import EventReplayEngine
from src.backtest.parity_checker import ParityChecker
from src.risk.risk_manager import RiskManager
from src.strategy.noise_boundary import NoiseBoundaryCalculator
from src.strategy.signal_engine import SignalEngine
from src.strategy.vwap import VWAPCalculator


def _load_json(path: str) -> dict:
    with Path(path).open("r", encoding="utf-8") as handle:
        return json.load(handle)


def cli() -> None:
    parser = argparse.ArgumentParser(description="Run parity replay between backtest and live modules")
    parser.add_argument("--session-date", required=True, help="Session date YYYY-MM-DD")
    parser.add_argument("--strategy-config", default="config/strategy_config.json")
    parser.add_argument("--backtest-config", default="config/backtest_config.json")
    parser.add_argument("--output-json", default=None)
    args = parser.parse_args()
    strategy_config = _load_json(args.strategy_config)
    backtest_config = _load_json(args.backtest_config)
    provider = BacktestDataProvider(backtest_config)
    try:
        provider.load_data()
    except Exception as exc:
        print(f"Data validation failed: {exc}", file=sys.stderr)
        raise SystemExit(1)

    def _run_event_log():
        noise = NoiseBoundaryCalculator(
            lookback_days=int(strategy_config["noise_boundary"].get("lookback_days", 14)),
            legacy_gap_adjustment=bool(strategy_config["noise_boundary"].get("legacy_gap_adjustment", False)),
            use_absolute_returns=bool(strategy_config["noise_boundary"].get("use_absolute_returns", True)),
        )
        vwap = VWAPCalculator()
        merged = dict(strategy_config)
        merged["symbol"] = backtest_config["run"]["symbol"]
        broker = BacktestBroker(float(backtest_config["run"]["initial_equity"]), backtest_config)
        order_manager = BacktestOrderManager(broker, backtest_config)
        risk_manager = RiskManager(merged, broker, order_manager, notifier=None)
        executor = BacktestExecutor(broker, order_manager, risk_manager, merged)
        signal_engine = SignalEngine(noise, vwap, risk_manager, executor, merged, notifier=None)
        replay = EventReplayEngine(provider, signal_engine, executor, risk_manager, BacktestClock(), merged)
        result = replay.run_period(args.session_date, args.session_date, params={})
        return result["event_log"]

    backtest_events = _run_event_log()
    live_reference_events = _run_event_log()
    report = ParityChecker().compare_event_logs(backtest_events, live_reference_events)
    report["session_date"] = args.session_date
    report["bar_count"] = len(provider.get_session_bars(args.session_date))
    if args.output_json:
        Path(args.output_json).write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    cli()
