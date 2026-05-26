"""Metrics calculators for backtest trades, equity, and folds."""

from __future__ import annotations

from datetime import date
from typing import Any

import numpy as np
import pandas as pd


class MetricsCalculator:
    """Compute trade-level, daily, fold, and aggregate metrics."""

    @staticmethod
    def calculate_trade_metrics(trades: pd.DataFrame) -> dict[str, Any]:
        if trades.empty:
            return {
                "total_trades": 0,
                "long_trades": 0,
                "short_trades": 0,
                "win_rate": 0.0,
                "average_win": 0.0,
                "average_loss": 0.0,
                "profit_factor": 0.0,
                "expectancy_per_trade": 0.0,
                "median_trade_pnl": 0.0,
                "largest_winner": 0.0,
                "largest_loser": 0.0,
                "average_holding_minutes": 0.0,
            }

        pnl = trades["pnl_usd"].astype(float)
        wins = pnl[pnl > 0]
        losses = pnl[pnl < 0]
        if abs(losses.sum()) > 0:
            profit_factor = float(wins.sum() / abs(losses.sum()))
        elif wins.sum() > 0:
            profit_factor = float("inf")
        else:
            profit_factor = 0.0
        hold_minutes = trades.get("holding_minutes", pd.Series([0.0] * len(trades))).astype(float)
        side_series = trades.get("side", pd.Series([""] * len(trades))).astype(str).str.upper()
        return {
            "total_trades": int(len(trades)),
            "long_trades": int((side_series == "LONG").sum()),
            "short_trades": int((side_series == "SHORT").sum()),
            "win_rate": float((pnl > 0).mean() * 100.0),
            "average_win": float(wins.mean()) if not wins.empty else 0.0,
            "average_loss": float(losses.mean()) if not losses.empty else 0.0,
            "profit_factor": float(profit_factor),
            "expectancy_per_trade": float(pnl.mean()),
            "median_trade_pnl": float(pnl.median()),
            "largest_winner": float(pnl.max()),
            "largest_loser": float(pnl.min()),
            "average_holding_minutes": float(hold_minutes.mean()) if not hold_minutes.empty else 0.0,
        }

    @staticmethod
    def calculate_daily_metrics(daily_equity: pd.DataFrame) -> dict[str, Any]:
        if daily_equity.empty:
            return {
                "total_return": 0.0,
                "cagr": 0.0,
                "annualised_volatility": 0.0,
                "sharpe_ratio": 0.0,
                "sortino_ratio": 0.0,
                "max_drawdown": 0.0,
                "calmar_ratio": 0.0,
                "best_day": 0.0,
                "worst_day": 0.0,
                "percent_profitable_days": 0.0,
            }

        equity = daily_equity["end_equity"].astype(float)
        returns = equity.pct_change().dropna()
        total_return = float((equity.iloc[-1] / equity.iloc[0] - 1.0) * 100.0) if equity.iloc[0] else 0.0
        date_series = pd.to_datetime(daily_equity["date"])
        periods = max((date_series.iloc[-1] - date_series.iloc[0]).days, 1)
        years = periods / 365.25
        cagr = (
            float(((equity.iloc[-1] / equity.iloc[0]) ** (1.0 / years) - 1.0) * 100.0)
            if equity.iloc[0] > 0
            else 0.0
        )
        vol = float(returns.std() * np.sqrt(252.0)) if len(returns) > 1 else 0.0
        sharpe = (
            float((returns.mean() / returns.std()) * np.sqrt(252.0))
            if returns.std() and returns.std() > 0
            else 0.0
        )
        downside = returns[returns < 0]
        sortino = (
            float((returns.mean() / downside.std()) * np.sqrt(252.0))
            if downside.std() and downside.std() > 0
            else 0.0
        )
        peak = equity.cummax()
        drawdown = equity / peak - 1.0
        max_dd = float(drawdown.min() * 100.0)
        calmar = float((cagr / abs(max_dd)) if max_dd != 0 else 0.0)
        return {
            "total_return": total_return,
            "cagr": cagr,
            "annualised_volatility": vol * 100.0,
            "sharpe_ratio": sharpe,
            "sortino_ratio": sortino,
            "max_drawdown": max_dd,
            "calmar_ratio": calmar,
            "best_day": float(returns.max() * 100.0) if not returns.empty else 0.0,
            "worst_day": float(returns.min() * 100.0) if not returns.empty else 0.0,
            "percent_profitable_days": float((returns > 0).mean() * 100.0) if not returns.empty else 0.0,
        }

    @classmethod
    def calculate_fold_metrics(
        cls,
        trades: pd.DataFrame,
        daily_equity: pd.DataFrame,
        start_date: date,
        end_date: date,
    ) -> dict[str, Any]:
        trade_metrics = cls.calculate_trade_metrics(trades)
        daily_metrics = cls.calculate_daily_metrics(daily_equity)
        return {
            "start_date": start_date.isoformat(),
            "end_date": end_date.isoformat(),
            "total_return": daily_metrics["total_return"],
            "cagr": daily_metrics["cagr"],
            "sharpe": daily_metrics["sharpe_ratio"],
            "sortino": daily_metrics["sortino_ratio"],
            "max_drawdown": daily_metrics["max_drawdown"],
            "profit_factor": trade_metrics["profit_factor"],
            "win_rate": trade_metrics["win_rate"],
            "total_trades": trade_metrics["total_trades"],
        }

    @classmethod
    def calculate_aggregate_metrics(
        cls,
        fold_metrics: pd.DataFrame,
        all_trades: pd.DataFrame,
        daily_equity: pd.DataFrame,
    ) -> dict[str, Any]:
        trade_metrics = cls.calculate_trade_metrics(all_trades)
        daily_metrics = cls.calculate_daily_metrics(daily_equity)
        profitable_folds = 0.0
        if not fold_metrics.empty and "total_return" in fold_metrics.columns:
            profitable_folds = float((fold_metrics["total_return"] > 0).mean() * 100.0)
        return {
            "total_return_pct": daily_metrics["total_return"],
            "cagr_pct": daily_metrics["cagr"],
            "sharpe": daily_metrics["sharpe_ratio"],
            "sortino": daily_metrics["sortino_ratio"],
            "max_drawdown_pct": daily_metrics["max_drawdown"],
            "profit_factor": trade_metrics["profit_factor"],
            "win_rate_pct": trade_metrics["win_rate"],
            "total_trades": trade_metrics["total_trades"],
            "profitable_folds_pct": profitable_folds,
        }
