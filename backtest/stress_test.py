"""Stress scenarios for allocation-based backtests."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Any, Dict, List

import numpy as np
import pandas as pd
try:
    from rich.console import Console
    from rich.table import Table
except ModuleNotFoundError:  # pragma: no cover
    class Table:  # type: ignore[no-redef]
        def __init__(self, title: str = "") -> None:
            self.title = title
            self.rows = []

        def add_column(self, *_: Any, **__: Any) -> None:
            return

        def add_row(self, *cols: str) -> None:
            self.rows.append(cols)

    class Console:  # type: ignore[no-redef]
        def print(self, obj: Any) -> None:
            if isinstance(obj, Table):
                print(obj.title)
                for row in obj.rows:
                    print(" | ".join(map(str, row)))
            else:
                print(obj)

from backtest.backtester import AllocationBacktester

__test__ = False


@dataclass
class StressTestResult:
    name: str
    stats: Dict[str, Any]


class StressTester:
    def __init__(self, backtester: AllocationBacktester) -> None:
        self.backtester = backtester
        self.console = Console()

    @staticmethod
    def _inject_crash_gaps(bars: pd.DataFrame, rng: np.random.Generator, n_points: int = 10) -> pd.DataFrame:
        out = bars.copy()
        if len(out) < 50:
            return out
        idx = rng.choice(np.arange(5, len(out) - 1), size=min(n_points, len(out) - 6), replace=False)
        for i in idx:
            gap = float(rng.uniform(0.05, 0.15))
            out.iloc[i, out.columns.get_loc("open")] *= 1.0 - gap
            out.iloc[i, out.columns.get_loc("close")] *= 1.0 - gap
            out.iloc[i, out.columns.get_loc("high")] = max(out.iloc[i]["open"], out.iloc[i]["close"])
            out.iloc[i, out.columns.get_loc("low")] = min(out.iloc[i]["open"], out.iloc[i]["close"])
        return out

    @staticmethod
    def _inject_atr_gaps(bars: pd.DataFrame, rng: np.random.Generator, n_points: int = 10) -> pd.DataFrame:
        out = bars.copy()
        tr = pd.concat(
            [
                (out["high"] - out["low"]).abs(),
                (out["high"] - out["close"].shift(1)).abs(),
                (out["low"] - out["close"].shift(1)).abs(),
            ],
            axis=1,
        ).max(axis=1)
        atr = tr.rolling(14).mean().bfill()
        idx = rng.choice(np.arange(20, len(out) - 1), size=min(n_points, len(out) - 21), replace=False)
        for i in idx:
            mult = float(rng.uniform(2.0, 5.0))
            jump = float(atr.iloc[i]) * mult
            sign = -1.0 if rng.random() < 0.5 else 1.0
            out.iloc[i, out.columns.get_loc("open")] = max(0.01, out.iloc[i - 1]["close"] + sign * jump)
            out.iloc[i, out.columns.get_loc("high")] = max(out.iloc[i]["high"], out.iloc[i]["open"])
            out.iloc[i, out.columns.get_loc("low")] = min(out.iloc[i]["low"], out.iloc[i]["open"])
        return out

    def run_all(self, *, symbol: str, start: datetime, end: datetime) -> List[StressTestResult]:
        base_bars = self.backtester.fetch_daily_bars(symbol, start, end)
        out: List[StressTestResult] = []

        out.append(self._run_crash_test(symbol, start, end, base_bars))
        out.append(self._run_gap_test(symbol, start, end, base_bars))
        out.append(self._run_misclassification_test(symbol, start, end, base_bars))
        self._print_summary(out)
        return out

    def _run_crash_test(self, symbol: str, start: datetime, end: datetime, bars: pd.DataFrame) -> StressTestResult:
        rng = np.random.default_rng(7)
        max_losses: List[float] = []
        cbreak_count = 0
        for _ in range(100):
            sim_bars = self._inject_crash_gaps(bars, rng)
            res = self.backtester.run(symbol=symbol, start=start, end=end, compare=False, provided_bars=sim_bars)
            peak = res.equity_curve["equity"].cummax()
            dd = (res.equity_curve["equity"] / peak - 1.0).min()
            max_losses.append(float(dd))
            if dd <= -0.10:
                cbreak_count += 1
        return StressTestResult(
            name="Crash Injection",
            stats={
                "mean_max_loss_pct": float(np.mean(max_losses) * 100.0),
                "worst_case_pct": float(np.min(max_losses) * 100.0),
                "circuit_breaker_rate_pct": float(cbreak_count / 100.0 * 100.0),
            },
        )

    def _run_gap_test(self, symbol: str, start: datetime, end: datetime, bars: pd.DataFrame) -> StressTestResult:
        rng = np.random.default_rng(17)
        expected_losses: List[float] = []
        actual_losses: List[float] = []
        for _ in range(100):
            sim_bars = self._inject_atr_gaps(bars, rng)
            expected_losses.append(float((sim_bars["open"] - sim_bars["close"].shift(1)).abs().mean()))
            res = self.backtester.run(symbol=symbol, start=start, end=end, compare=False, provided_bars=sim_bars)
            actual_losses.append(float(res.metrics["max_drawdown_pct"]))
        return StressTestResult(
            name="Gap Risk",
            stats={
                "expected_gap_abs": float(np.mean(expected_losses)),
                "actual_max_dd_pct": float(np.mean(actual_losses)),
            },
        )

    def _run_misclassification_test(
        self, symbol: str, start: datetime, end: datetime, bars: pd.DataFrame
    ) -> StressTestResult:
        """Label-noise at decision time (per-bar), not a one-time regime-id permutation."""
        rows: List[Dict[str, Any]] = []
        for pct in (0.0, 0.10, 0.25, 0.50):
            res = self.backtester.run(
                symbol=symbol,
                start=start,
                end=end,
                compare=False,
                provided_bars=bars,
                misclassification_noise_pct=float(pct),
                random_seed=99,
            )
            rows.append(
                {
                    "noise_pct": float(pct),
                    "max_drawdown_pct": float(res.metrics["max_drawdown_pct"]),
                    "total_return_pct": float(res.metrics["total_return_pct"]),
                }
            )
        worst_dd = min(float(r["max_drawdown_pct"]) for r in rows)
        blown_up = bool(worst_dd <= -20.0)
        return StressTestResult(
            name="Regime Misclassification",
            stats={
                "by_noise_level": rows,
                "worst_max_drawdown_pct": worst_dd,
                "blown_up": blown_up,
            },
        )

    def _print_summary(self, results: List[StressTestResult]) -> None:
        t = Table(title="Stress Test Summary")
        t.add_column("Scenario")
        t.add_column("Result")
        for r in results:
            txt = ", ".join([f"{k}={v}" for k, v in r.stats.items()])
            t.add_row(r.name, txt)
        self.console.print(t)
