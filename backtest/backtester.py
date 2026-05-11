"""Allocation-based walk-forward backtester (no per-trade stop simulation)."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from alpaca.data.historical import StockHistoricalDataClient
from alpaca.data.requests import StockBarsRequest
from alpaca.data.timeframe import TimeFrame
try:
    from rich.console import Console
    from rich.table import Table
except ModuleNotFoundError:  # pragma: no cover - fallback for minimal envs
    class Table:  # type: ignore[no-redef]
        def __init__(self, title: str = "") -> None:
            self.title = title
            self.rows: List[Tuple[str, str]] = []

        def add_column(self, *_: Any, **__: Any) -> None:
            return

        def add_row(self, *cols: str) -> None:
            if len(cols) >= 2:
                self.rows.append((cols[0], cols[1]))

    class Console:  # type: ignore[no-redef]
        def print(self, obj: Any) -> None:
            if isinstance(obj, Table):
                print(obj.title)
                for r in obj.rows:
                    print(f"{r[0]}: {r[1]}")
            else:
                print(obj)

import config
from core.regime_strategies import StrategyOrchestrator, allocation_delta_exceeds_rebalance
from data.feature_engineering import build_hmm_feature_matrix, dropna_features_and_return
from hmm_engine import RegimeInfo, RegimeState, VolatilityHmmEngine
from stock_bars import get_stock_bars_sip_safe

logger = logging.getLogger(__name__)


@dataclass
class BacktestRunResult:
    symbol: str
    started_at: datetime
    output_dir: str
    equity_curve: pd.DataFrame
    trade_log: pd.DataFrame
    regime_history: pd.DataFrame
    benchmark_comparison: pd.DataFrame
    metrics: Dict[str, Any]


class AllocationBacktester:
    """Walk-forward backtester that targets allocation and rebalances on material change."""

    def __init__(
        self,
        *,
        initial_capital: float = config.BACKTEST.initial_capital,
        slippage_pct: float = config.BACKTEST.slippage_pct,
        fee_per_share: float = 0.000003,
        commission_per_trade: float = 0.0,
        rebalance_threshold: float = config.STRATEGY.rebalance.rebalance_threshold,
        fill_delay_bars: int = 1,
        train_window: int = config.BACKTEST.train_window,
        test_window: int = config.BACKTEST.test_window,
        step_size: int = config.BACKTEST.step_size,
        risk_free_rate: float = config.BACKTEST.risk_free_rate,
        fractional_shares: Optional[bool] = None,
        whole_shares_only: Optional[bool] = None,
    ) -> None:
        self.initial_capital = float(initial_capital)
        self.slippage_pct = float(slippage_pct)
        self.fee_per_share = float(fee_per_share)
        self.commission_per_trade = float(commission_per_trade)
        self.rebalance_threshold = float(rebalance_threshold)
        self.fill_delay_bars = int(fill_delay_bars)
        self.train_window = int(train_window)
        self.test_window = int(test_window)
        self.step_size = int(step_size)
        self.risk_free_rate = float(risk_free_rate)
        # Fractional / whole-share mode: explicit override wins, else fall back to
        # ``BACKTEST.fractional_shares`` (defaults True). ``whole_shares_only`` is
        # the legacy alias and inverts the meaning.
        if whole_shares_only is not None:
            self.fractional_shares = not bool(whole_shares_only)
        elif fractional_shares is not None:
            self.fractional_shares = bool(fractional_shares)
        else:
            self.fractional_shares = bool(getattr(config.BACKTEST, "fractional_shares", True))
        self.console = Console()
        self.data_client = StockHistoricalDataClient(
            api_key=config.ALPACA_DATA_KEY,
            secret_key=config.ALPACA_DATA_SECRET,
        )

    def _timestamped_output_dir(self, symbol: str) -> Path:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        out = Path("backtest_logs") / f"{stamp}_{symbol.upper()}"
        out.mkdir(parents=True, exist_ok=True)
        return out

    def fetch_daily_bars(self, symbol: str, start: datetime, end: datetime) -> pd.DataFrame:
        req = StockBarsRequest(
            symbol_or_symbols=symbol.upper(),
            timeframe=TimeFrame.Day,
            start=start,
            end=end,
            feed=config.ALPACA_BARS_FEED,
        )
        bars = get_stock_bars_sip_safe(self.data_client, req).df
        if bars.empty:
            raise ValueError(f"No bars returned for {symbol}.")
        if isinstance(bars.index, pd.MultiIndex):
            bars = bars.droplevel("symbol")
        bars = bars.reset_index().rename(columns=str.lower)
        bars["timestamp"] = pd.to_datetime(bars["timestamp"], utc=True)
        bars = bars.sort_values("timestamp").set_index("timestamp")
        return bars[["open", "high", "low", "close", "volume"]].astype(float)

    def _safe_state(self, regime_id: int, confidence: float, probs: np.ndarray) -> RegimeState:
        return RegimeState(
            label=f"REGIME_{regime_id}",
            state_id=int(regime_id),
            probability=float(confidence),
            state_probabilities=probs.copy(),
            is_confirmed=True,
        )

    def _allocation_for_regime(
        self,
        regime_id: int,
        regime_infos: Sequence[RegimeInfo],
        bars_until_now: pd.DataFrame,
        probs: np.ndarray,
        confidence: float,
    ) -> Tuple[float, str]:
        orchestrator = StrategyOrchestrator(list(regime_infos))
        rs = self._safe_state(regime_id, confidence, probs)
        sig = orchestrator.generate_signals(
            symbols=["SYMBOL"],
            bars={"SYMBOL": bars_until_now},
            regime_state=rs,
            is_flickering=False,
            current_allocations_pct=None,
        )
        if not sig:
            return 0.0, "FLAT"
        signal = sig[0]
        target = float(signal.position_size_pct) * float(signal.leverage)
        return float(max(0.0, target)), signal.strategy_name

    def _exec_rebalance(
        self,
        cash: float,
        shares: float,
        price: float,
        target_alloc: float,
        *,
        range_pct: float = 0.0,
    ) -> Tuple[float, float, Dict[str, Any]]:
        equity = cash + float(shares) * price
        raw_target = (equity * target_alloc / price) if price > 0 else 0.0
        if self.fractional_shares:
            target_shares: float = float(raw_target)
        else:
            target_shares = float(int(raw_target))
        delta = target_shares - float(shares)
        traded = abs(delta) > 1e-9
        slip = float(self.slippage_pct) + float(config.BACKTEST.slippage_range_mult) * max(0.0, float(range_pct))
        exec_price = price * (1.0 + slip) if delta > 0 else price * (1.0 - slip)
        cash -= delta * exec_price
        if traded:
            cash -= abs(delta) * self.fee_per_share + self.commission_per_trade
        return cash, target_shares, {
            "delta_shares": float(delta),
            "exec_price": float(exec_price),
            "fees": float(abs(delta) * self.fee_per_share + (self.commission_per_trade if traded else 0.0)),
            "target_shares": float(target_shares),
        }

    def _run_walk_forward(
        self,
        symbol: str,
        bars: pd.DataFrame,
        *,
        shuffle_regimes: bool = False,
        random_seed: int = 42,
        misclassification_noise_pct: float = 0.0,
    ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        if len(bars) < self.train_window + self.test_window:
            raise ValueError("Not enough bars for at least one IS/OOS window.")

        full_features_raw, full_logret_raw = build_hmm_feature_matrix(
            bars, zscore_window=config.HMM.feature_zscore_window
        )
        full_features, full_logret = dropna_features_and_return(full_features_raw, full_logret_raw)
        if full_features.empty:
            raise ValueError("Feature pipeline produced no valid rows.")
        valid_idx = full_features.index
        if len(valid_idx) < self.train_window + self.test_window:
            raise ValueError(
                f"Need >= {self.train_window + self.test_window} valid feature bars; got {len(valid_idx)}."
            )

        cash = self.initial_capital
        shares: float = 0.0
        current_alloc = 0.0
        pending_target: Optional[float] = None
        pending_meta: Dict[str, Any] = {}
        trades: List[Dict[str, Any]] = []
        equity_rows: List[Dict[str, Any]] = []
        regimes: List[Dict[str, Any]] = []
        rng = np.random.default_rng(random_seed)

        window_start = 0
        min_oos = max(1, int(self.test_window) // 4)
        while window_start + self.train_window + self.test_window <= len(valid_idx):
            is_start = window_start
            is_end = window_start + self.train_window
            oos_end = min(is_end + self.test_window, len(valid_idx))
            if oos_end - is_end < min_oos:
                logger.info(
                    "walk_forward: skipping fold ending at %s — OOS span %d < min_oos %d",
                    valid_idx[oos_end - 1] if oos_end > 0 else "?",
                    oos_end - is_end,
                    min_oos,
                )
                break

            is_index = valid_idx[is_start:is_end]
            is_features = full_features.loc[is_index]
            is_logret = full_logret.loc[is_index]
            hmm = VolatilityHmmEngine()
            ovr = min(int(config.HMM.min_model_train_bars), len(is_features))
            hmm.fit(
                is_features.to_numpy(dtype=float),
                is_logret.to_numpy(dtype=float),
                min_train_bars_override=ovr,
            )
            regime_infos = list(hmm._regime_infos)

            if shuffle_regimes and regime_infos:
                ids = [x.regime_id for x in regime_infos]
                shuffled = ids.copy()
                rng.shuffle(shuffled)
                id_map = dict(zip(ids, shuffled))
            else:
                id_map = {}

            for i in range(is_end, oos_end):
                ts = valid_idx[i]
                row = bars.loc[ts]
                open_px = float(row["open"])
                close_px = float(row["close"])

                rng_pct = float(abs(float(row["high"]) - float(row["low"])) / max(abs(open_px), 1e-9))
                if pending_target is not None:
                    cash, shares, exec_meta = self._exec_rebalance(
                        cash, shares, open_px, pending_target, range_pct=rng_pct
                    )
                    trades.append(
                        {
                            "timestamp": ts,
                            "symbol": symbol,
                            "target_allocation": pending_target,
                            "prev_allocation": current_alloc,
                            "confidence": pending_meta.get("confidence", 0.0),
                            "regime_id": pending_meta.get("regime_id", -1),
                            "regime_name": pending_meta.get("regime_name", "UNKNOWN"),
                            "strategy_name": pending_meta.get("strategy_name", "UNKNOWN"),
                            **exec_meta,
                        }
                    )
                    current_alloc = pending_target
                    pending_target = None
                    pending_meta = {}

                equity = cash + shares * close_px
                current_alloc_now = (shares * close_px / equity) if equity != 0 else 0.0

                oos_clean = full_features.loc[:ts]
                if oos_clean.empty or len(oos_clean) < 2:
                    continue
                probs = hmm.predict_regime_proba(oos_clean.to_numpy(dtype=float))[-1]
                regime_id = int(np.argmax(probs))
                if id_map:
                    regime_id = int(id_map.get(regime_id, regime_id))
                if misclassification_noise_pct > 0.0 and rng.random() < float(misclassification_noise_pct):
                    others = [j for j in range(len(regime_infos)) if j != regime_id]
                    if others:
                        regime_id = int(rng.choice(others))
                confidence = float(probs[regime_id]) if regime_id < len(probs) else float(np.max(probs))
                regime_name = next((r.regime_name for r in regime_infos if r.regime_id == regime_id), f"REGIME_{regime_id}")
                target_alloc, strategy_name = self._allocation_for_regime(regime_id, regime_infos, bars.loc[:ts], probs, confidence)

                if allocation_delta_exceeds_rebalance(current_alloc_now, target_alloc, self.rebalance_threshold):
                    pending_target = float(target_alloc)
                    pending_meta = {
                        "confidence": confidence,
                        "regime_id": regime_id,
                        "regime_name": regime_name,
                        "strategy_name": strategy_name,
                    }

                equity_rows.append(
                    {
                        "timestamp": ts,
                        "symbol": symbol,
                        "cash": cash,
                        "shares": shares,
                        "close": close_px,
                        "equity": equity,
                        "allocation": current_alloc_now,
                    }
                )
                regimes.append(
                    {
                        "timestamp": ts,
                        "symbol": symbol,
                        "regime_id": regime_id,
                        "regime_name": regime_name,
                        "confidence": confidence,
                        "target_allocation": target_alloc,
                    }
                )

            window_start += self.step_size

        if not equity_rows:
            raise ValueError("No evaluable OOS bars after feature warmups; expand backtest date range.")
        eq_df = pd.DataFrame(equity_rows).sort_values("timestamp").drop_duplicates("timestamp", keep="last")
        trades_df = pd.DataFrame(trades).sort_values("timestamp") if trades else pd.DataFrame()
        regime_df = pd.DataFrame(regimes).sort_values("timestamp").drop_duplicates("timestamp", keep="last")
        return eq_df, trades_df, regime_df

    def _benchmark_buy_hold(self, eq: pd.DataFrame) -> pd.Series:
        px = eq.set_index("timestamp")["close"]
        shares = self.initial_capital / float(px.iloc[0])
        return shares * px

    def _benchmark_sma200(self, eq: pd.DataFrame) -> pd.Series:
        px = eq.set_index("timestamp")["close"]
        sma = px.rolling(200).mean()
        alloc = (px > sma).astype(float)
        shares = (self.initial_capital * alloc / px).fillna(0.0)
        if not self.fractional_shares:
            shares = shares.astype(int).astype(float)
        cash = self.initial_capital
        out: List[float] = []
        cur_sh: float = 0.0
        for p, sh in zip(px.values, shares.values):
            delta = float(sh) - float(cur_sh)
            cash -= delta * float(p)
            cur_sh = float(sh)
            out.append(cash + cur_sh * float(p))
        return pd.Series(out, index=px.index)

    def _benchmark_random(
        self,
        eq: pd.DataFrame,
        trades: pd.DataFrame,
        target_choices: np.ndarray,
        n_seeds: int = 100,
    ) -> Tuple[float, float]:
        px = eq.set_index("timestamp")["close"]
        ret = px.pct_change().fillna(0.0)
        rng = np.random.default_rng(123)
        totals: List[float] = []
        for _ in range(n_seeds):
            cash = self.initial_capital
            sh: float = 0.0
            for i, p in enumerate(px.values):
                target = float(rng.choice(target_choices))
                tr_pct = float(abs(ret.iloc[i])) if i > 0 else 0.0
                cash, sh, _ = self._exec_rebalance(cash, sh, float(p), target, range_pct=tr_pct)
            totals.append(cash + sh * float(px.iloc[-1]))
        return float(np.mean(totals)), float(np.std(totals))

    def run(
        self,
        *,
        symbol: str,
        start: datetime,
        end: datetime,
        compare: bool = False,
        provided_bars: Optional[pd.DataFrame] = None,
        shuffle_regimes: bool = False,
        random_seed: int = 42,
        misclassification_noise_pct: float = 0.0,
    ) -> BacktestRunResult:
        bars = provided_bars.copy() if provided_bars is not None else self.fetch_daily_bars(symbol, start, end)
        eq_df, trades_df, regime_df = self._run_walk_forward(
            symbol=symbol,
            bars=bars,
            shuffle_regimes=shuffle_regimes,
            random_seed=random_seed,
            misclassification_noise_pct=misclassification_noise_pct,
        )
        from backtest.performance import compute_performance_metrics, print_performance_report

        metrics = compute_performance_metrics(
            equity_curve=eq_df,
            trades=trades_df,
            regime_history=regime_df,
            risk_free_rate=self.risk_free_rate,
        )

        benchmark_rows: List[Dict[str, Any]] = []
        if compare and not eq_df.empty:
            strategy_total = float(eq_df["equity"].iloc[-1])
            bh = self._benchmark_buy_hold(eq_df)
            sma = self._benchmark_sma200(eq_df)
            choices = regime_df["target_allocation"].dropna().to_numpy() if not regime_df.empty else np.array([0.0, 0.6, 1.0])
            if len(choices) == 0:
                choices = np.array([0.0, 0.6, 1.0])
            rand_mu, rand_sd = self._benchmark_random(
                eq_df,
                trades_df,
                target_choices=choices,
            )
            benchmark_rows.extend(
                [
                    {"benchmark": "strategy", "final_equity": strategy_total, "note": "walk-forward HMM allocation"},
                    {"benchmark": "buy_and_hold", "final_equity": float(bh.iloc[-1]), "note": "always long"},
                    {"benchmark": "sma200_trend", "final_equity": float(sma.iloc[-1]), "note": "long above SMA200"},
                    {"benchmark": "random_100", "final_equity": rand_mu, "note": f"std={rand_sd:.2f}"},
                ]
            )

        benchmark_df = pd.DataFrame(benchmark_rows)
        out_dir = self._timestamped_output_dir(symbol)
        eq_df.to_csv(out_dir / "equity_curve.csv", index=False)
        (trades_df if not trades_df.empty else pd.DataFrame(columns=["timestamp"])).to_csv(out_dir / "trade_log.csv", index=False)
        regime_df.to_csv(out_dir / "regime_history.csv", index=False)
        benchmark_df.to_csv(out_dir / "benchmark_comparison.csv", index=False)

        print_performance_report(
            console=self.console,
            symbol=symbol,
            metrics=metrics,
            regime_stats=metrics.get("regime_stats", pd.DataFrame()),
            confidence_stats=metrics.get("confidence_stats", pd.DataFrame()),
            benchmark_df=benchmark_df,
        )
        self.console.print(f"[green]Backtest logs saved:[/green] {out_dir}")

        return BacktestRunResult(
            symbol=symbol,
            started_at=datetime.now(timezone.utc),
            output_dir=str(out_dir),
            equity_curve=eq_df,
            trade_log=trades_df,
            regime_history=regime_df,
            benchmark_comparison=benchmark_df,
            metrics=metrics,
        )


def print_backtest_header(symbol: str, start: datetime, end: datetime, compare: bool) -> None:
    c = Console()
    t = Table(title="Allocation Walk-Forward Backtest")
    t.add_column("Field")
    t.add_column("Value")
    t.add_row("Symbol", symbol.upper())
    t.add_row("Start", str(start.date()))
    t.add_row("End", str(end.date()))
    t.add_row("IS/OOS/Step", f"{config.BACKTEST.train_window}/{config.BACKTEST.test_window}/{config.BACKTEST.step_size}")
    t.add_row("Compare Benchmarks", "Yes" if compare else "No")
    c.print(t)
