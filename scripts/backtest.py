#!/usr/bin/env python3
"""Offline backtest runner for the SPY noise-boundary strategy."""

# flake8: noqa: E402

from __future__ import annotations

import sys
from pathlib import Path

# Running as `python scripts/backtest.py` puts `scripts/` on sys.path, not the repo root.
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import argparse
import csv
import json
from dataclasses import dataclass
from datetime import datetime

import numpy as np
import pandas as pd
import pytz

from src.broker.alpaca_client import AlpacaClient
from src.data.market_data import MarketDataService
from src.strategy.noise_boundary import NoiseBoundaryCalculator
from src.strategy.vwap import VWAPCalculator
from src.utils.market_hours import is_signal_check_time, to_et


NY_TZ = pytz.timezone("America/New_York")


@dataclass
class SimPosition:
    side: str
    qty: int
    entry_price: float
    entry_time: datetime


def run_backtest(
    symbol: str,
    start: datetime,
    end: datetime,
    slippage_bps: float = 1.0,
    output_path: Path = Path("backtest_trades.csv"),
) -> dict[str, float]:
    config = json.loads(Path("config/strategy_config.json").read_text(encoding="utf-8"))
    alpaca_client = AlpacaClient(data_feed=config.get("data_feed", "sip"))
    market_data = MarketDataService(alpaca_client)
    noise_calc = NoiseBoundaryCalculator(config["noise_boundary"]["lookback_days"])
    vwap_calc = VWAPCalculator()
    minute_bars = market_data.get_historical_minute_bars(symbol, start, end)
    daily_bars = market_data.get_historical_daily_bars(symbol, config["noise_boundary"]["lookback_days"])
    if minute_bars.empty or daily_bars.empty:
        raise ValueError("No bars returned for backtest")

    boundaries = noise_calc.calculate_boundaries(daily_bars, float(minute_bars["open"].iloc[0]))
    trades: list[dict[str, object]] = []
    position: SimPosition | None = None
    equity = 100_000.0
    slippage = slippage_bps / 10_000.0

    for _, bar in minute_bars.iterrows():
        bar_time = to_et(pd.Timestamp(bar["timestamp"]).to_pydatetime())
        bar_obj = type("Bar", (), dict(high=bar["high"], low=bar["low"], close=bar["close"], volume=bar["volume"]))
        vwap = vwap_calc.update(bar_obj)
        price = float(bar["close"])

        if position is not None:
            exit_price, exit_reason = _exit_price(position, price, boundaries, vwap, slippage)
            if exit_reason:
                pnl = (exit_price - position.entry_price) * position.qty * (1 if position.side == "LONG" else -1)
                equity += pnl
                trades.append(_trade_row(position, bar_time, exit_price, pnl, exit_reason))
                position = None

        if position is None and is_signal_check_time(bar_time):
            signal = noise_calc.check_signal(price, boundaries)
            if signal in {"LONG", "SHORT"}:
                fill_price = price * (1 + slippage if signal == "LONG" else 1 - slippage)
                qty = int(equity // fill_price)
                if qty > 0:
                    position = SimPosition(signal, qty, fill_price, bar_time)

    _write_trades(output_path, trades)
    return summarise_trades(trades)


def _exit_price(
    position: SimPosition,
    price: float,
    boundaries: dict[str, float],
    vwap: float | None,
    slippage: float,
) -> tuple[float, str]:
    if position.side == "LONG":
        stop = max(boundaries["lower"], vwap if vwap is not None else boundaries["lower"])
        if price < stop:
            return price * (1 - slippage), "vwap_exit"
    else:
        stop = min(boundaries["upper"], vwap if vwap is not None else boundaries["upper"])
        if price > stop:
            return price * (1 + slippage), "vwap_exit"
    return 0.0, ""


def _trade_row(
    position: SimPosition,
    exit_time: datetime,
    exit_price: float,
    pnl: float,
    reason: str,
) -> dict[str, object]:
    return {
        "entry_time": position.entry_time.isoformat(),
        "exit_time": exit_time.isoformat(),
        "side": position.side,
        "entry_price": position.entry_price,
        "exit_price": exit_price,
        "pnl_usd": pnl,
        "exit_reason": reason,
    }


def _write_trades(output_path: Path, trades: list[dict[str, object]]) -> None:
    fieldnames = ["entry_time", "exit_time", "side", "entry_price", "exit_price", "pnl_usd", "exit_reason"]
    with output_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(trades)


def summarise_trades(trades: list[dict[str, object]]) -> dict[str, float]:
    if not trades:
        return {
            "total_return_pct": 0.0,
            "annualised_return_pct": 0.0,
            "sharpe_ratio": 0.0,
            "sortino_ratio": 0.0,
            "max_drawdown_pct": 0.0,
            "win_rate_pct": 0.0,
            "avg_win": 0.0,
            "avg_loss": 0.0,
            "total_trades": 0.0,
        }
    pnl = np.array([float(trade["pnl_usd"]) for trade in trades])
    equity_curve = 100_000.0 + np.cumsum(pnl)
    returns = pnl / 100_000.0
    drawdowns = equity_curve / np.maximum.accumulate(equity_curve) - 1.0
    wins = pnl[pnl > 0]
    losses = pnl[pnl < 0]
    downside = returns[returns < 0]
    return {
        "total_return_pct": float((equity_curve[-1] / 100_000.0 - 1.0) * 100.0),
        "annualised_return_pct": float(returns.mean() * 252 * 100.0),
        "sharpe_ratio": float((returns.mean() / returns.std()) * np.sqrt(252)) if returns.std() else 0.0,
        "sortino_ratio": float((returns.mean() / downside.std()) * np.sqrt(252)) if downside.std() else 0.0,
        "max_drawdown_pct": float(drawdowns.min() * 100.0),
        "win_rate_pct": float((len(wins) / len(pnl)) * 100.0),
        "avg_win": float(wins.mean()) if len(wins) else 0.0,
        "avg_loss": float(losses.mean()) if len(losses) else 0.0,
        "total_trades": float(len(trades)),
    }


def cli() -> None:
    parser = argparse.ArgumentParser(description="Backtest SPY noise-boundary momentum")
    parser.add_argument("--symbol", default="SPY")
    parser.add_argument("--start", default="2020-01-01")
    parser.add_argument("--end", default=datetime.now(NY_TZ).date().isoformat())
    parser.add_argument("--slippage-bps", type=float, default=1.0)
    parser.add_argument("--output", default="backtest_trades.csv")
    args = parser.parse_args()
    start = NY_TZ.localize(datetime.fromisoformat(args.start))
    end = NY_TZ.localize(datetime.fromisoformat(args.end))
    summary = run_backtest(args.symbol, start, end, args.slippage_bps, Path(args.output))
    for key, value in summary.items():
        print(f"{key}: {value:.4f}")


if __name__ == "__main__":
    cli()
