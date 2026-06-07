"""Walk-forward optimizer and OOS backtest runner."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from datetime import date, timedelta
from typing import Any

import pandas as pd

from src.backtest.backtest_broker import BacktestBroker
from src.backtest.backtest_clock import BacktestClock
from src.backtest.backtest_executor import BacktestExecutor
from src.backtest.backtest_order_manager import BacktestOrderManager
from src.backtest.event_replay import EventReplayEngine
from src.backtest.metrics import MetricsCalculator
from src.backtest.parameter_grid import ParameterGrid
from src.risk.risk_manager import RiskManager
from src.strategy.noise_boundary import NoiseBoundaryCalculator
from src.strategy.signal_engine import SignalEngine
from src.strategy.vwap import VWAPCalculator


@dataclass
class WalkForwardFold:
    fold_id: int
    train_start: date
    train_end: date
    purge_start: date
    purge_end: date
    test_start: date
    test_end: date


@dataclass
class WalkForwardResult:
    folds: list[WalkForwardFold]
    selected_params_by_fold: list[dict[str, Any]]
    parameter_surface: list[dict[str, Any]]
    trades: pd.DataFrame
    vwap_diagnostic: pd.DataFrame
    daily_equity: pd.DataFrame
    fold_metrics: pd.DataFrame
    aggregate_metrics: dict[str, Any]


class WalkForwardEngine:
    """Builds folds, optimizes on train windows, and evaluates OOS windows."""

    def __init__(self, data_provider, base_strategy_config: dict, backtest_config: dict) -> None:
        self.data_provider = data_provider
        self.base_strategy_config = base_strategy_config
        self.backtest_config = backtest_config
        self.metrics = MetricsCalculator()
        self.grid = ParameterGrid(backtest_config.get("parameter_grid", {}))
        self.run_id = self._make_run_id(backtest_config["run"]["run_name"])
        self._params_limit = backtest_config.get("_runtime", {}).get("params_limit")
        self._fold_limit = backtest_config.get("_runtime", {}).get("fold_limit")

    def build_folds(self) -> list[WalkForwardFold]:
        wf_cfg = self.backtest_config["walk_forward"]
        run_cfg = self.backtest_config["run"]
        start = pd.Timestamp(run_cfg["start_date"]).date()
        end = pd.Timestamp(run_cfg["end_date"]).date()
        train_months = int(wf_cfg["train_months"])
        test_months = int(wf_cfg["test_months"])
        step_months = int(wf_cfg["step_months"])
        purge_days = int(wf_cfg.get("purge_days_between_train_test", 1))

        folds: list[WalkForwardFold] = []
        fold_id = 1
        cursor = pd.Timestamp(start)
        while True:
            train_start = cursor.date()
            train_end = (cursor + pd.DateOffset(months=train_months) - pd.Timedelta(days=1)).date()
            purge_start = train_end + timedelta(days=1)
            purge_end = purge_start + timedelta(days=max(purge_days - 1, 0))
            test_start = purge_end + timedelta(days=1)
            test_end = (pd.Timestamp(test_start) + pd.DateOffset(months=test_months) - pd.Timedelta(days=1)).date()
            if test_end > end:
                break
            folds.append(
                WalkForwardFold(
                    fold_id=fold_id,
                    train_start=train_start,
                    train_end=train_end,
                    purge_start=purge_start,
                    purge_end=purge_end,
                    test_start=test_start,
                    test_end=test_end,
                )
            )
            fold_id += 1
            cursor = cursor + pd.DateOffset(months=step_months)
            if self._fold_limit is not None and len(folds) >= int(self._fold_limit):
                break
        return folds

    def run(self) -> WalkForwardResult:
        folds = self.build_folds()
        if not folds:
            raise RuntimeError("No valid walk-forward folds built for configured date range")

        selected_params_rows: list[dict[str, Any]] = []
        parameter_surface_rows: list[dict[str, Any]] = []
        trades_all: list[pd.DataFrame] = []
        vwap_diag_all: list[pd.DataFrame] = []
        equity_all: list[pd.DataFrame] = []
        fold_metrics_rows: list[dict[str, Any]] = []

        for fold in folds:
            selected_params, surface_df = self.optimise_on_train(fold)
            parameter_surface_rows.extend(surface_df.to_dict("records"))
            if selected_params is None:
                continue
            selected_params_rows.append(
                {
                    "fold_id": fold.fold_id,
                    "param_name": json.dumps(selected_params, sort_keys=True),
                    "param_value": "",
                    "train_score": selected_params["_train_score"],
                    "train_sharpe": selected_params["_train_sharpe"],
                    "train_max_drawdown": selected_params["_train_max_drawdown"],
                    "train_trade_count": selected_params["_train_trade_count"],
                }
            )
            test_result = self.test_out_of_sample(fold, selected_params)
            if not test_result["trades"].empty:
                trades_all.append(test_result["trades"])
            if not test_result["vwap_diagnostic"].empty:
                vwap_diag_all.append(test_result["vwap_diagnostic"])
            if not test_result["daily_equity"].empty:
                equity_all.append(test_result["daily_equity"])
            fold_metrics_rows.append(test_result["fold_metrics"])

        trades_df = pd.concat(trades_all, ignore_index=True) if trades_all else pd.DataFrame()
        vwap_diag_df = pd.concat(vwap_diag_all, ignore_index=True) if vwap_diag_all else pd.DataFrame()
        daily_equity_df = pd.concat(equity_all, ignore_index=True) if equity_all else pd.DataFrame()
        fold_metrics_df = pd.DataFrame(fold_metrics_rows)
        aggregate = self.metrics.calculate_aggregate_metrics(fold_metrics_df, trades_df, daily_equity_df)
        return WalkForwardResult(
            folds=folds,
            selected_params_by_fold=selected_params_rows,
            parameter_surface=parameter_surface_rows,
            trades=trades_df,
            vwap_diagnostic=vwap_diag_df,
            daily_equity=daily_equity_df,
            fold_metrics=fold_metrics_df,
            aggregate_metrics=aggregate,
        )

    def optimise_on_train(self, fold: WalkForwardFold) -> tuple[dict[str, Any] | None, pd.DataFrame]:
        opt_cfg = self.backtest_config.get("optimization", {})
        constraints = opt_cfg.get("constraints", {})
        min_train_trades = int(self.backtest_config["walk_forward"].get("min_train_trades", 1))
        combos = self.grid.combinations()
        if self._params_limit is not None:
            combos = combos[: int(self._params_limit)]
        rows = []
        best_params = None
        best_score = float("-inf")
        for params in combos:
            run_result = self._run_window(
                window_start=fold.train_start,
                window_end=fold.train_end,
                params=params,
                fold_id=fold.fold_id,
                window_type="train",
            )
            fold_metrics = run_result["fold_metrics"]
            trade_count = int(fold_metrics["total_trades"])
            accepted = True
            rejection_reason = ""
            if trade_count < min_train_trades:
                accepted = False
                rejection_reason = "min_train_trades"
            if accepted and "max_drawdown_pct" in constraints:
                if abs(float(fold_metrics["max_drawdown"])) > float(constraints["max_drawdown_pct"]):
                    accepted = False
                    rejection_reason = "max_drawdown"
            if accepted and "min_profit_factor" in constraints:
                if float(fold_metrics["profit_factor"]) < float(constraints["min_profit_factor"]):
                    accepted = False
                    rejection_reason = "profit_factor"
            if accepted and "min_win_rate_pct" in constraints:
                if float(fold_metrics["win_rate"]) < float(constraints["min_win_rate_pct"]):
                    accepted = False
                    rejection_reason = "win_rate"

            score = self._score_from_fold_metrics(fold_metrics)
            param_hash = self._params_hash(params)
            rows.append(
                {
                    "fold_id": fold.fold_id,
                    "param_hash": param_hash,
                    "params_json": json.dumps(params, sort_keys=True),
                    "train_score": score,
                    "train_return": fold_metrics["total_return"],
                    "train_sharpe": fold_metrics["sharpe"],
                    "train_max_drawdown": fold_metrics["max_drawdown"],
                    "train_profit_factor": fold_metrics["profit_factor"],
                    "train_trade_count": trade_count,
                    "accepted": accepted,
                    "rejection_reason": rejection_reason,
                }
            )
            if accepted and score > best_score:
                best_score = score
                best_params = dict(params)
                best_params["_train_score"] = score
                best_params["_train_sharpe"] = float(fold_metrics["sharpe"])
                best_params["_train_max_drawdown"] = float(fold_metrics["max_drawdown"])
                best_params["_train_trade_count"] = trade_count
        return best_params, pd.DataFrame(rows)

    def test_out_of_sample(self, fold: WalkForwardFold, selected_params: dict) -> dict[str, Any]:
        clean_params = {k: v for k, v in selected_params.items() if not k.startswith("_")}
        run_result = self._run_window(
            window_start=fold.test_start,
            window_end=fold.test_end,
            params=clean_params,
            fold_id=fold.fold_id,
            window_type="test",
        )
        return run_result

    def _run_window(
        self,
        *,
        window_start: date,
        window_end: date,
        params: dict[str, Any],
        fold_id: int,
        window_type: str,
    ) -> dict[str, Any]:
        merged_strategy = self.grid.merge_with_base_config(self.base_strategy_config, params)
        noise_cfg = merged_strategy.get("noise_boundary", {})
        noise_calc = NoiseBoundaryCalculator(
            lookback_days=int(noise_cfg.get("lookback_days", 14)),
            legacy_gap_adjustment=bool(noise_cfg.get("legacy_gap_adjustment", False)),
            use_absolute_returns=bool(noise_cfg.get("use_absolute_returns", True)),
        )
        vwap_calc = VWAPCalculator()
        run_cfg = self.backtest_config["run"]
        initial_equity = float(run_cfg.get("initial_equity", 25_000.0))
        merged_strategy["symbol"] = run_cfg["symbol"]
        broker = BacktestBroker(initial_equity, self.backtest_config)
        order_manager = BacktestOrderManager(broker, self.backtest_config)
        risk_manager = RiskManager(merged_strategy, broker, order_manager, notifier=None)
        executor = BacktestExecutor(broker, order_manager, risk_manager, merged_strategy)
        params_hash = self._params_hash(params)
        executor.set_context(
            run_id=self.run_id,
            fold_id=fold_id,
            window_type=window_type,
            params_hash=params_hash,
        )
        signal_engine = SignalEngine(noise_calc, vwap_calc, risk_manager, executor, merged_strategy, notifier=None)
        replay = EventReplayEngine(
            data_provider=self.data_provider,
            signal_engine=signal_engine,
            executor=executor,
            risk_manager=risk_manager,
            clock=BacktestClock(),
            config=merged_strategy,
        )
        period_result = replay.run_period(window_start, window_end, params)
        trades = pd.DataFrame(period_result["trade_log"])
        daily_equity = pd.DataFrame(period_result["daily_equity"])
        fold_metrics = self.metrics.calculate_fold_metrics(trades, daily_equity, window_start, window_end)
        fold_metrics["fold_id"] = fold_id
        fold_metrics["window_type"] = window_type
        return {
            "trades": trades,
            "vwap_diagnostic": pd.DataFrame(period_result["vwap_diagnostic"]),
            "daily_equity": daily_equity,
            "fold_metrics": fold_metrics,
            "event_log": period_result["event_log"],
        }

    @staticmethod
    def _score_from_fold_metrics(metrics: dict[str, Any]) -> float:
        sharpe = float(metrics.get("sharpe", 0.0))
        max_drawdown_pct = abs(float(metrics.get("max_drawdown", 0.0)))
        profit_factor = float(metrics.get("profit_factor", 0.0))
        turnover_penalty = float(metrics.get("total_trades", 0.0)) / 10_000.0
        return sharpe - (0.05 * max_drawdown_pct) + (0.10 * profit_factor) - (0.02 * turnover_penalty)

    @staticmethod
    def _params_hash(params: dict[str, Any]) -> str:
        payload = json.dumps(params, sort_keys=True).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()[:12]

    @staticmethod
    def _make_run_id(run_name: str) -> str:
        ts = pd.Timestamp.now(tz="UTC").strftime("%Y%m%d_%H%M%S")
        slug = "".join(ch if ch.isalnum() or ch in {"-", "_"} else "_" for ch in run_name)
        return f"{slug}_{ts}"
