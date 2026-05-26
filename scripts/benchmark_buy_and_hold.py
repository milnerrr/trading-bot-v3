#!/usr/bin/env python3
"""Compute SPY buy-and-hold benchmark metrics per validation window."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def _load_daily_bars(path: Path) -> pd.DataFrame:
    df = pd.read_parquet(path).copy()
    if "date" in df.columns:
        df["date"] = pd.to_datetime(df["date"])
        df = df.set_index("date")
    elif not isinstance(df.index, pd.DatetimeIndex):
        raise ValueError(f"Expected date column or DatetimeIndex in {path}")
    return df.sort_index()


def _window_metrics(daily: pd.DataFrame, start: str, end: str) -> dict:
    window = daily.loc[start:end]
    if window.empty:
        raise ValueError(f"No daily bars for window {start} -> {end}")
    close = window["close"].astype(float)
    total_return_pct = float(100.0 * (close.iloc[-1] / close.iloc[0] - 1.0))
    daily_returns = close.pct_change().dropna()
    if len(daily_returns) > 1 and daily_returns.std(ddof=1) > 0:
        sharpe = float(np.sqrt(252.0) * daily_returns.mean() / daily_returns.std(ddof=1))
    else:
        sharpe = 0.0
    equity_curve = (1.0 + daily_returns).cumprod()
    if equity_curve.empty:
        max_drawdown_pct = 0.0
    else:
        max_drawdown_pct = float(100.0 * (equity_curve / equity_curve.cummax() - 1.0).min())
    daily_vol_pct = float(100.0 * daily_returns.std(ddof=1)) if len(daily_returns) > 1 else 0.0
    return {
        "start": start,
        "end": end,
        "total_return_pct": round(total_return_pct, 4),
        "sharpe": round(sharpe, 4),
        "max_drawdown_pct": round(max_drawdown_pct, 4),
        "profit_factor": None,
        "daily_vol_pct": round(daily_vol_pct, 4),
        "trading_days": int(len(window)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Compute SPY buy-and-hold benchmark by window")
    parser.add_argument("--daily-bars", default="data/raw/spy_daily.parquet")
    parser.add_argument("--windows", default="docs/backtesting/configs/benchmark_windows.json")
    parser.add_argument("--output", default="output/benchmarks/buy_and_hold_by_window.json")
    args = parser.parse_args()

    daily = _load_daily_bars(Path(args.daily_bars))
    windows_cfg = json.loads(Path(args.windows).read_text(encoding="utf-8"))
    results = {"windows": {}}
    for window_id, spec in windows_cfg["windows"].items():
        results["windows"][window_id] = _window_metrics(daily, spec["start"], spec["end"])

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Wrote benchmark to {output_path}")


if __name__ == "__main__":
    main()
