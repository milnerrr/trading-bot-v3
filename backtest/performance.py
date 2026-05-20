"""Performance and reporting for allocation-based backtests."""

from __future__ import annotations

from typing import Any, Dict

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


def _safe_div(a: float, b: float) -> float:
    return float(a / b) if b not in (0, 0.0) else 0.0


def compute_profit_factor(trades: pd.DataFrame, *, pnl_column: str = "net_pnl") -> float:
    """Profit factor from per-trade PnL: gross wins / abs(gross losses).

    Returns ``inf`` when there are winning trades and no losing trades, ``0`` when
    there are no winners, and ``0`` for an empty trade frame.
    """
    if trades is None or trades.empty:
        return 0.0
    col = pnl_column
    if col not in trades.columns:
        if "pnl" in trades.columns:
            col = "pnl"
        elif "net_pnl" in trades.columns:
            col = "net_pnl"
        else:
            return 0.0
    pnl = pd.to_numeric(trades[col], errors="coerce").fillna(0.0)
    gross_profit = float(pnl[pnl > 0].sum())
    gross_loss = float(pnl[pnl < 0].sum())
    if gross_loss == 0.0:
        return float("inf") if gross_profit > 0.0 else 0.0
    return gross_profit / abs(gross_loss)


def profit_factor_for_json(value: float) -> float:
    """JSON-safe profit factor (``inf`` becomes a large finite sentinel)."""
    if value == float("inf"):
        return 1e9
    if value != value:  # NaN
        return 0.0
    return float(value)


def _drawdown_stats(equity: pd.Series) -> Dict[str, float]:
    peak = equity.cummax()
    dd = (equity / peak) - 1.0
    max_dd = float(dd.min())
    underwater = dd < 0
    runs = (underwater != underwater.shift(1)).cumsum()
    dd_durations = underwater.groupby(runs).sum()
    max_duration = int(dd_durations.max()) if len(dd_durations) else 0
    return {"max_drawdown": abs(max_dd), "max_drawdown_days": max_duration}


def _longest_underwater(equity: pd.Series) -> int:
    peak = equity.cummax()
    underwater = (equity < peak).astype(int)
    runs = (underwater != underwater.shift(1)).cumsum()
    return int(underwater.groupby(runs).sum().max() or 0)


def compute_performance_metrics(
    *,
    equity_curve: pd.DataFrame,
    trades: pd.DataFrame,
    regime_history: pd.DataFrame,
    risk_free_rate: float,
) -> Dict[str, Any]:
    eq = equity_curve.sort_values("timestamp").copy()
    eq["ret"] = eq["equity"].pct_change().fillna(0.0)
    daily_rf = (1.0 + float(risk_free_rate)) ** (1.0 / 252.0) - 1.0
    excess = eq["ret"] - daily_rf

    total_return = _safe_div(float(eq["equity"].iloc[-1]), float(eq["equity"].iloc[0])) - 1.0 if len(eq) > 1 else 0.0
    years = max(len(eq) / 252.0, 1e-9)
    cagr = (1.0 + total_return) ** (1.0 / years) - 1.0 if len(eq) > 1 else 0.0
    vol = float(excess.std(ddof=0))
    downside = np.minimum(excess.to_numpy(), 0.0)
    downside_std = float(np.std(downside, ddof=0))

    sharpe = _safe_div(float(excess.mean()) * np.sqrt(252.0), vol)
    sortino = _safe_div(float(excess.mean()) * np.sqrt(252.0), downside_std)
    dd_stats = _drawdown_stats(eq["equity"])
    calmar = _safe_div(cagr, abs(dd_stats["max_drawdown"]))

    trades_df = trades.copy() if not trades.empty else pd.DataFrame(columns=["target_allocation"])
    if "delta_shares" in trades_df.columns and "exec_price" in trades_df.columns:
        trades_df["gross_pnl"] = -(trades_df["delta_shares"] * trades_df["exec_price"])
        trades_df["pnl"] = trades_df["gross_pnl"] - trades_df.get("fees", 0.0)
    elif "net_pnl" in trades_df.columns:
        trades_df["pnl"] = pd.to_numeric(trades_df["net_pnl"], errors="coerce").fillna(0.0)
    elif "pnl" not in trades_df.columns:
        trades_df["pnl"] = 0.0

    wins = trades_df[trades_df["pnl"] > 0]
    losses = trades_df[trades_df["pnl"] < 0]
    win_rate = _safe_div(len(wins), len(trades_df))
    avg_win = float(wins["pnl"].mean()) if not wins.empty else 0.0
    avg_loss = float(losses["pnl"].mean()) if not losses.empty else 0.0
    profit_factor = compute_profit_factor(trades_df, pnl_column="pnl")

    max_consec_losses = 0
    cur_losses = 0
    for p in trades_df["pnl"].tolist():
        if p < 0:
            cur_losses += 1
            max_consec_losses = max(max_consec_losses, cur_losses)
        else:
            cur_losses = 0

    eq_m = eq.set_index("timestamp")["equity"].resample("ME").last().dropna()
    monthly_ret = eq_m.pct_change().dropna()
    worst_month = float(monthly_ret.min()) if not monthly_ret.empty else 0.0
    worst_day = float(eq["ret"].min()) if len(eq) else 0.0

    merged = regime_history.merge(eq[["timestamp", "ret"]], on="timestamp", how="left") if not regime_history.empty else pd.DataFrame()
    regime_stats = pd.DataFrame()
    if not merged.empty:
        grp = merged.groupby(["regime_id", "regime_name"], as_index=False)
        regime_stats = grp.agg(
            pct_time_in=("timestamp", "count"),
            return_contribution=("ret", "sum"),
            sharpe=("ret", lambda x: _safe_div(float(np.mean(x)) * np.sqrt(252.0), float(np.std(x, ddof=0)))),
        )
        regime_stats["pct_time_in"] = regime_stats["pct_time_in"] / regime_stats["pct_time_in"].sum()
        if "regime_name" not in trades_df.columns:
            trades_df = trades_df.copy()
            trades_df["regime_name"] = "UNKNOWN"
        trade_reg = trades_df.groupby("regime_name", as_index=False).agg(
            avg_trade_pnl=("pnl", "mean"),
            win_rate=("pnl", lambda x: float((x > 0).mean()) if len(x) else 0.0),
        )
        regime_stats = regime_stats.merge(trade_reg, on="regime_name", how="left").fillna(0.0)

    conf_stats = pd.DataFrame()
    if "confidence" in trades_df.columns and not trades_df.empty:
        bins = [-np.inf, 0.5, 0.6, 0.7, np.inf]
        labels = ["< 50%", "50-60%", "60-70%", "70%+"]
        trades_df["confidence_bucket"] = pd.cut(trades_df["confidence"], bins=bins, labels=labels)
        conf_stats = trades_df.groupby("confidence_bucket", observed=False, as_index=False).agg(
            trades=("pnl", "count"),
            sharpe=("pnl", lambda x: _safe_div(float(np.mean(x)), float(np.std(x, ddof=0)))),
            win_rate=("pnl", lambda x: float((x > 0).mean()) if len(x) else 0.0),
            avg_pnl=("pnl", "mean"),
        )
        for c in ("trades", "sharpe", "win_rate", "avg_pnl"):
            conf_stats[c] = conf_stats[c].fillna(0.0)

    return {
        "total_return_pct": total_return * 100.0,
        "cagr_pct": cagr * 100.0,
        "sharpe": sharpe,
        "sortino": sortino,
        "calmar": calmar,
        "max_drawdown_pct": dd_stats["max_drawdown"] * 100.0,
        "max_drawdown_days": dd_stats["max_drawdown_days"],
        "win_rate": win_rate,
        "avg_win": avg_win,
        "avg_loss": avg_loss,
        "profit_factor": profit_factor,
        "total_trades": int(len(trades_df)),
        "avg_holding_period": 1.0,
        "worst_day_pct": worst_day * 100.0,
        "worst_month_pct": worst_month * 100.0,
        "max_consecutive_losses": max_consec_losses,
        "longest_time_underwater_days": _longest_underwater(eq["equity"]),
        "regime_stats": regime_stats,
        "confidence_stats": conf_stats,
    }


def print_performance_report(
    *,
    console: Console,
    symbol: str,
    metrics: Dict[str, Any],
    regime_stats: pd.DataFrame,
    confidence_stats: pd.DataFrame,
    benchmark_df: pd.DataFrame,
) -> None:
    core = Table(title=f"Backtest Performance - {symbol.upper()}")
    core.add_column("Metric")
    core.add_column("Value", justify="right")
    core.add_row("Total Return", f"{metrics['total_return_pct']:.2f}%")
    core.add_row("CAGR", f"{metrics['cagr_pct']:.2f}%")
    core.add_row("Sharpe", f"{metrics['sharpe']:.2f}")
    core.add_row("Sortino", f"{metrics['sortino']:.2f}")
    core.add_row("Calmar", f"{metrics['calmar']:.2f}")
    core.add_row("Max Drawdown", f"{metrics['max_drawdown_pct']:.2f}%")
    core.add_row("Max DD Duration", f"{metrics['max_drawdown_days']} days")
    core.add_row("Win Rate", f"{metrics['win_rate']*100:.2f}%")
    core.add_row("Avg Win/Loss", f"{metrics['avg_win']:.2f} / {metrics['avg_loss']:.2f}")
    core.add_row("Profit Factor", f"{metrics['profit_factor']:.2f}")
    core.add_row("Total Trades", str(metrics["total_trades"]))
    core.add_row("Avg Holding", f"{metrics['avg_holding_period']:.2f} bars")
    core.add_row("Worst Day", f"{metrics['worst_day_pct']:.2f}%")
    core.add_row("Worst Month", f"{metrics['worst_month_pct']:.2f}%")
    core.add_row("Max Consecutive Losses", str(metrics["max_consecutive_losses"]))
    core.add_row("Longest Underwater", f"{metrics['longest_time_underwater_days']} days")
    console.print(core)

    if not regime_stats.empty:
        t = Table(title="Regime-Specific Performance")
        t.add_column("Regime")
        t.add_column("% Time In", justify="right")
        t.add_column("Return Contribution", justify="right")
        t.add_column("Avg Trade P&L", justify="right")
        t.add_column("Win Rate", justify="right")
        t.add_column("Sharpe", justify="right")
        for _, r in regime_stats.iterrows():
            t.add_row(
                str(r["regime_name"]),
                f"{float(r['pct_time_in'])*100:.2f}%",
                f"{float(r['return_contribution'])*100:.2f}%",
                f"{float(r.get('avg_trade_pnl', 0.0)):.2f}",
                f"{float(r.get('win_rate', 0.0))*100:.2f}%",
                f"{float(r['sharpe']):.2f}",
            )
        console.print(t)

    if not confidence_stats.empty:
        t = Table(title="Confidence Bucket Performance")
        t.add_column("Confidence")
        t.add_column("Trades", justify="right")
        t.add_column("Sharpe", justify="right")
        t.add_column("Win Rate", justify="right")
        t.add_column("Avg P&L", justify="right")
        for _, r in confidence_stats.iterrows():
            t.add_row(
                str(r["confidence_bucket"]),
                str(int(r["trades"])),
                f"{float(r['sharpe']):.2f}",
                f"{float(r['win_rate'])*100:.2f}%",
                f"{float(r['avg_pnl']):.2f}",
            )
        console.print(t)

    if not benchmark_df.empty:
        t = Table(title="Benchmark Comparison")
        t.add_column("Benchmark")
        t.add_column("Final Equity", justify="right")
        t.add_column("Note")
        for _, r in benchmark_df.iterrows():
            t.add_row(str(r["benchmark"]), f"{float(r['final_equity']):.2f}", str(r["note"]))
        console.print(t)
