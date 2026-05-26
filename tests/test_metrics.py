"""Tests for MetricsCalculator."""

from __future__ import annotations

import pandas as pd

from src.backtest.metrics import MetricsCalculator


def test_sharpe_and_drawdown_known_sample():
    daily = pd.DataFrame(
        {
            "date": pd.to_datetime(["2026-01-01", "2026-01-02", "2026-01-03", "2026-01-04"]),
            "end_equity": [100.0, 101.0, 99.0, 102.0],
        }
    )
    metrics = MetricsCalculator.calculate_daily_metrics(daily)
    assert metrics["sharpe_ratio"] != 0.0
    assert metrics["max_drawdown"] < 0.0


def test_profit_factor_handles_zero_losses():
    trades = pd.DataFrame({"pnl_usd": [10.0, 5.0], "side": ["LONG", "SHORT"], "holding_minutes": [10, 20]})
    metrics = MetricsCalculator.calculate_trade_metrics(trades)
    assert metrics["profit_factor"] > 0.0
    assert metrics["win_rate"] == 100.0


def test_win_rate_handles_empty_trades():
    metrics = MetricsCalculator.calculate_trade_metrics(pd.DataFrame())
    assert metrics["total_trades"] == 0
    assert metrics["win_rate"] == 0.0
