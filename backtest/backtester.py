"""Allocation-based walk-forward backtester (no per-trade stop simulation).

Two paths exist:

- **Daily path** (legacy): HMM trains and signals are generated on daily OHLCV.
  Execution is one fill per day. Retained for legacy comparisons.
- **Intraday path** (5m, live-parity): HMM still trains/infers on **daily** SPY
  bars but the strategy's ``generate_signals`` is fed **5-minute** OHLCV — same
  cadence as live. The regime applied to each intraday bar at timestamp ``t`` is
  the most recent regime derivable from daily bars whose close is *strictly
  before* ``t`` (the prior closed daily bar), matching live's behaviour of only
  stepping regime on closed daily boundaries.

The path is selected by ``config.BACKTEST.signal_timeframe`` (``"5Min"`` →
intraday, ``"1Day"`` → legacy daily).
"""

from __future__ import annotations

import json
import logging
import time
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
        signal_timeframe: Optional[str] = None,
        hmm_timeframe: Optional[str] = None,
        intraday_bar_minutes: Optional[int] = None,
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
        # Timeframe mode selection — defaults from config but caller can override.
        self.signal_timeframe = str(
            signal_timeframe
            if signal_timeframe is not None
            else getattr(config.BACKTEST, "signal_timeframe", "5Min")
        )
        self.hmm_timeframe = str(
            hmm_timeframe
            if hmm_timeframe is not None
            else getattr(config.BACKTEST, "hmm_timeframe", "1Day")
        )
        self.intraday_bar_minutes = int(
            intraday_bar_minutes
            if intraday_bar_minutes is not None
            else getattr(config.BACKTEST, "intraday_bar_minutes", 5)
        )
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

    def fetch_intraday_bars(
        self, symbol: str, start: datetime, end: datetime, *, minutes: Optional[int] = None
    ) -> pd.DataFrame:
        """Fetch N-minute OHLCV bars (default ``intraday_bar_minutes``)."""
        from alpaca.data.timeframe import TimeFrame as _TF, TimeFrameUnit

        m = int(minutes if minutes is not None else self.intraday_bar_minutes)
        tf = _TF(m, TimeFrameUnit.Minute)
        req = StockBarsRequest(
            symbol_or_symbols=symbol.upper(),
            timeframe=tf,
            start=start,
            end=end,
            feed=config.ALPACA_BARS_FEED,
        )
        bars = get_stock_bars_sip_safe(self.data_client, req).df
        if bars.empty:
            raise ValueError(f"No intraday bars returned for {symbol}.")
        if isinstance(bars.index, pd.MultiIndex):
            bars = bars.droplevel("symbol")
        bars = bars.reset_index().rename(columns=str.lower)
        bars["timestamp"] = pd.to_datetime(bars["timestamp"], utc=True)
        bars = bars.sort_values("timestamp").set_index("timestamp")
        return bars[["open", "high", "low", "close", "volume"]].astype(float)

    @staticmethod
    def _daily_from_intraday(intraday: pd.DataFrame) -> pd.DataFrame:
        """Aggregate intraday OHLCV into UTC-normalized daily bars.

        Used in tests and as a defensive fallback when the caller passes only
        intraday data. In production we prefer real daily bars (Alpaca's daily
        session aggregation respects RTH).
        """
        if intraday.empty:
            return intraday
        idx = pd.DatetimeIndex(intraday.index)
        if idx.tz is None:
            idx = idx.tz_localize(timezone.utc)
        else:
            idx = idx.tz_convert(timezone.utc)
        grouped = intraday.copy()
        grouped.index = idx
        day_key = grouped.index.normalize()
        agg = grouped.groupby(day_key).agg(
            open=("open", "first"),
            high=("high", "max"),
            low=("low", "min"),
            close=("close", "last"),
            volume=("volume", "sum"),
        )
        agg.index = pd.DatetimeIndex(agg.index, tz="UTC")
        return agg.astype(float)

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

    # ------------------------------------------------------------------
    # Intraday (5-minute) path — daily HMM, 5-minute strategy signals
    # ------------------------------------------------------------------

    def _run_walk_forward_intraday(
        self,
        symbol: str,
        intraday_bars: pd.DataFrame,
        daily_bars: pd.DataFrame,
        *,
        shuffle_regimes: bool = False,
        random_seed: int = 42,
        misclassification_noise_pct: float = 0.0,
    ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """5m-execution walk-forward.

        - HMM is fit/inferred on daily features only (same as live).
        - Intraday signals at timestamp ``t`` use only intraday bars ≤ ``t`` and
          the regime predicted from daily features strictly *before* ``t`` (i.e.
          the prior closed daily bar). This rules out look-ahead from the same
          day's later 5-minute bars or the daily close that will eventually
          contain them.
        - Trades fill at the next 5-minute bar's open (``fill_delay_bars`` =1).
        """
        if intraday_bars.empty:
            raise ValueError("No intraday bars provided.")
        if daily_bars.empty:
            raise ValueError("No daily bars provided for HMM.")
        debug_log_path = Path(
            "/Users/milnerr/Library/Mobile Documents/com~apple~CloudDocs/Coding/trading-bot-v3/.cursor/debug-a393eb.log"
        )
        debug_session_id = "a393eb"
        debug_run_id = f"pre-fix-{int(time.time() * 1000)}"

        def _dbg(hypothesis_id: str, location: str, message: str, data: Dict[str, Any]) -> None:
            payload = {
                "sessionId": debug_session_id,
                "runId": debug_run_id,
                "hypothesisId": hypothesis_id,
                "location": location,
                "message": message,
                "data": data,
                "timestamp": int(time.time() * 1000),
            }
            try:
                with debug_log_path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(payload) + "\n")
            except Exception:
                pass

        # #region agent log
        _dbg(
            "H1",
            "backtest/backtester.py:_run_walk_forward_intraday:entry",
            "intraday walk-forward entry",
            {
                "symbol": symbol,
                "daily_rows": int(len(daily_bars)),
                "intraday_rows": int(len(intraday_bars)),
                "daily_start": str(daily_bars.index.min()) if len(daily_bars) else None,
                "daily_end": str(daily_bars.index.max()) if len(daily_bars) else None,
                "feature_zscore_window": int(config.HMM.feature_zscore_window),
                "train_window": int(self.train_window),
                "test_window": int(self.test_window),
            },
        )
        # #endregion

        # Daily feature pipeline drives HMM training and walk-forward window
        # boundaries — same as the legacy path.
        full_features_raw, full_logret_raw = build_hmm_feature_matrix(
            daily_bars, zscore_window=config.HMM.feature_zscore_window
        )
        full_features, full_logret = dropna_features_and_return(full_features_raw, full_logret_raw)
        if full_features.empty and len(full_features_raw.columns) > 0:
            all_nan_cols = [str(c) for c in full_features_raw.columns if int(full_features_raw[c].notna().sum()) == 0]
            if all_nan_cols and len(all_nan_cols) < len(full_features_raw.columns):
                # #region agent log
                _dbg(
                    "H5",
                    "backtest/backtester.py:_run_walk_forward_intraday:drop_all_nan_cols",
                    "dropping feature columns that are entirely NaN for this run",
                    {
                        "all_nan_cols": all_nan_cols,
                        "raw_cols_before": int(len(full_features_raw.columns)),
                    },
                )
                # #endregion
                reduced_features_raw = full_features_raw.drop(columns=all_nan_cols)
                full_features, full_logret = dropna_features_and_return(reduced_features_raw, full_logret_raw)
                # #region agent log
                _dbg(
                    "H5",
                    "backtest/backtester.py:_run_walk_forward_intraday:after_drop_all_nan_cols",
                    "feature counts after dropping fully-NaN columns",
                    {
                        "raw_cols_after": int(len(reduced_features_raw.columns)),
                        "clean_rows_after": int(len(full_features)),
                        "clean_cols_after": int(len(full_features.columns)),
                    },
                )
                # #endregion
        # #region agent log
        _dbg(
            "H2",
            "backtest/backtester.py:_run_walk_forward_intraday:feature_dropna",
            "daily feature pipeline counts",
            {
                "raw_rows": int(len(full_features_raw)),
                "raw_cols": int(len(full_features_raw.columns)),
                "clean_rows": int(len(full_features)),
                "clean_cols": int(len(full_features.columns)),
                "raw_nan_rows_any": int(full_features_raw.isna().any(axis=1).sum()) if len(full_features_raw) else 0,
                "logret_rows": int(len(full_logret_raw)),
            },
        )
        # #endregion
        if full_features.empty:
            # #region agent log
            _dbg(
                "H3",
                "backtest/backtester.py:_run_walk_forward_intraday:full_features_empty",
                "no valid feature rows after dropna",
                {
                    "raw_rows": int(len(full_features_raw)),
                    "raw_cols": int(len(full_features_raw.columns)),
                    "nan_count_by_col": {
                        str(c): int(full_features_raw[c].isna().sum()) for c in full_features_raw.columns
                    },
                    "non_nan_count_by_col": {
                        str(c): int(full_features_raw[c].notna().sum()) for c in full_features_raw.columns
                    },
                },
            )
            # #endregion
            raise ValueError("Daily feature pipeline produced no valid rows.")
        valid_idx = full_features.index
        # #region agent log
        _dbg(
            "H4",
            "backtest/backtester.py:_run_walk_forward_intraday:valid_idx",
            "post-clean feature index stats",
            {
                "valid_idx_len": int(len(valid_idx)),
                "valid_idx_start": str(valid_idx.min()) if len(valid_idx) else None,
                "valid_idx_end": str(valid_idx.max()) if len(valid_idx) else None,
                "required_len": int(self.train_window + self.test_window),
            },
        )
        # #endregion
        if len(valid_idx) < self.train_window + self.test_window:
            raise ValueError(
                f"Need >= {self.train_window + self.test_window} valid daily feature bars; got {len(valid_idx)}."
            )

        intraday_idx = pd.DatetimeIndex(intraday_bars.index)
        if intraday_idx.tz is None:
            intraday_bars = intraday_bars.copy()
            intraday_bars.index = intraday_idx.tz_localize(timezone.utc)
        else:
            intraday_bars = intraday_bars.tz_convert(timezone.utc) if hasattr(intraday_bars, "tz_convert") else intraday_bars

        cash = self.initial_capital
        shares: float = 0.0
        current_alloc = 0.0
        pending_target: Optional[float] = None
        pending_meta: Dict[str, Any] = {}
        trades: List[Dict[str, Any]] = []
        equity_rows: List[Dict[str, Any]] = []
        regimes: List[Dict[str, Any]] = []
        rng = np.random.default_rng(random_seed)

        ind_cfg = config.STRATEGY.indicators
        min_intraday_rows = int(ind_cfg.min_ohlcv_bars)

        min_oos = max(1, int(self.test_window) // 4)
        window_start = 0
        fold_no = 0
        while window_start + self.train_window + self.test_window <= len(valid_idx):
            fold_no += 1
            is_start = window_start
            is_end = window_start + self.train_window
            oos_end = min(is_end + self.test_window, len(valid_idx))
            if oos_end - is_end < min_oos:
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

            orchestrator = StrategyOrchestrator(list(regime_infos))

            # OOS window in daily index — restrict intraday timestamps to the
            # corresponding calendar span, so prior folds aren't replayed.
            oos_start_ts = valid_idx[is_end]
            oos_end_ts = valid_idx[oos_end - 1]
            day_start = pd.Timestamp(oos_start_ts).tz_convert(timezone.utc).normalize()
            # Include the entire last OOS day plus a small spillover for
            # post-close prints that some feeds carry.
            day_end = (
                pd.Timestamp(oos_end_ts).tz_convert(timezone.utc).normalize()
                + pd.Timedelta(days=1)
            )
            mask = (intraday_bars.index >= day_start) & (intraday_bars.index < day_end)
            window_intraday = intraday_bars.loc[mask]
            if window_intraday.empty:
                window_start += self.step_size
                continue

            fold_started = time.perf_counter()
            for i, ts in enumerate(window_intraday.index):
                row = window_intraday.iloc[i]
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

                # Daily regime as of strictly-prior closed daily bar (no look-ahead).
                ts_day = pd.Timestamp(ts).tz_convert(timezone.utc).normalize()
                prior_daily_features = full_features.loc[full_features.index < ts_day]
                if len(prior_daily_features) < 2:
                    # Not enough warmup to predict regime — only equity-track.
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
                    continue

                probs = hmm.predict_regime_proba(prior_daily_features.to_numpy(dtype=float))[-1]
                regime_id = int(np.argmax(probs))
                if id_map:
                    regime_id = int(id_map.get(regime_id, regime_id))
                if misclassification_noise_pct > 0.0 and rng.random() < float(misclassification_noise_pct):
                    others = [j for j in range(len(regime_infos)) if j != regime_id]
                    if others:
                        regime_id = int(rng.choice(others))
                confidence = float(probs[regime_id]) if regime_id < len(probs) else float(np.max(probs))
                regime_name = next(
                    (r.regime_name for r in regime_infos if r.regime_id == regime_id),
                    f"REGIME_{regime_id}",
                )

                # 5-minute bar history fed into strategy — STRICTLY ≤ current ts.
                bar_history = intraday_bars.loc[:ts]
                if len(bar_history) < min_intraday_rows:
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
                    continue

                rs = self._safe_state(regime_id, confidence, probs)
                signals = orchestrator.generate_signals(
                    symbols=[symbol],
                    bars={symbol: bar_history},
                    regime_state=rs,
                    is_flickering=False,
                    current_allocations_pct=None,
                )
                if signals:
                    sig = signals[0]
                    target_alloc = float(max(0.0, float(sig.position_size_pct) * float(sig.leverage)))
                    strategy_name = sig.strategy_name
                else:
                    target_alloc = 0.0
                    strategy_name = "FLAT"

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
            raise ValueError(
                "No evaluable intraday bars after feature warmups; expand date range or check intraday data coverage."
            )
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
        provided_intraday_bars: Optional[pd.DataFrame] = None,
        shuffle_regimes: bool = False,
        random_seed: int = 42,
        misclassification_noise_pct: float = 0.0,
    ) -> BacktestRunResult:
        is_intraday = str(self.signal_timeframe).lower().startswith("5") or "min" in str(self.signal_timeframe).lower()

        if is_intraday:
            # Daily bars drive HMM; intraday bars drive strategy/execution.
            daily_bars = (
                provided_bars.copy()
                if provided_bars is not None
                else self.fetch_daily_bars(symbol, start, end)
            )
            intraday_bars = (
                provided_intraday_bars.copy()
                if provided_intraday_bars is not None
                else self.fetch_intraday_bars(symbol, start, end)
            )
            eq_df, trades_df, regime_df = self._run_walk_forward_intraday(
                symbol=symbol,
                intraday_bars=intraday_bars,
                daily_bars=daily_bars,
                shuffle_regimes=shuffle_regimes,
                random_seed=random_seed,
                misclassification_noise_pct=misclassification_noise_pct,
            )
            bars = daily_bars  # used downstream only as a reference
        else:
            bars = (
                provided_bars.copy()
                if provided_bars is not None
                else self.fetch_daily_bars(symbol, start, end)
            )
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

        # Capture timeframe metadata so consumers can tell which path produced
        # the run (daily-only vs. live-parity intraday + daily HMM).
        run_meta = {
            "symbol": symbol.upper(),
            "signal_timeframe": self.signal_timeframe,
            "hmm_timeframe": self.hmm_timeframe,
            "intraday_bar_minutes": self.intraday_bar_minutes if is_intraday else None,
            "execution_cadence": (
                f"{self.intraday_bar_minutes}m" if is_intraday else "1D"
            ),
            "fractional_shares": bool(self.fractional_shares),
            "initial_capital": float(self.initial_capital),
            "rebalance_threshold": float(self.rebalance_threshold),
            "train_window_daily_bars": int(self.train_window),
            "test_window_daily_bars": int(self.test_window),
            "step_size_daily_bars": int(self.step_size),
            "started_at_utc": datetime.now(timezone.utc).isoformat(),
            "n_equity_rows": int(len(eq_df)),
            "n_trades": int(len(trades_df)),
        }
        (out_dir / "run_metadata.json").write_text(json.dumps(run_meta, indent=2))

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
    t.add_row("Signal Timeframe", str(getattr(config.BACKTEST, "signal_timeframe", "1Day")))
    t.add_row("HMM Timeframe", str(getattr(config.BACKTEST, "hmm_timeframe", "1Day")))
    t.add_row("Compare Benchmarks", "Yes" if compare else "No")
    c.print(t)
