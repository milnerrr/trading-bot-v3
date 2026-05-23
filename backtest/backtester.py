"""Allocation-based walk-forward backtester (no per-trade stop simulation).

Two paths exist:

- **Daily path** (research mode / legacy): HMM trains and signals are generated
  on daily OHLCV. Execution is one fill per day. Fast — use for parameter
  sweeps via ``mode="research"`` or ``signal_timeframe="1Day"``.
- **Intraday path** (validation mode, 5m live-parity): HMM still trains/infers
  on **daily** SPY bars but the strategy's ``generate_signals`` is fed
  **5-minute** OHLCV — same cadence as live. The regime applied to each
  intraday bar at timestamp ``t`` is derived from daily bars whose close is
  *strictly before* ``t`` (prior closed daily bar), matching live's behaviour
  of only stepping regime on closed daily boundaries.

The path is selected by ``mode`` (``"research"`` / ``"validation"``) or
explicit ``signal_timeframe``. ``signal_eval_interval_minutes`` throttles the
strategy call in validation mode (default = ``intraday_bar_minutes`` ⇒ live
parity); larger values are recorded as non-parity in ``run_metadata.json``.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from alpaca.data.historical import CryptoHistoricalDataClient, StockHistoricalDataClient
from alpaca.data.requests import CryptoBarsRequest, StockBarsRequest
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
from backtest.bar_cache import BarCache, BarCacheKey
from backtest.risk_rejection_log import write_risk_rejection_log_csv
from backtest.strategy_diagnostics import write_strategy_filter_attribution_csv
from core.regime_strategies import StrategyOrchestrator, allocation_delta_exceeds_rebalance
from crypto_bars import get_crypto_bars
from data.feature_engineering import build_hmm_feature_matrix, dropna_features_and_return
from hmm_engine import RegimeInfo, RegimeState, VolatilityHmmEngine
from path_sanitize import sanitize_path_component
from archive.equities.stock_bars import get_stock_bars_sip_safe

logger = logging.getLogger(__name__)


# Recognised backtest modes. ``research`` = fast daily strategy-signal mode for
# parameter sweeps. ``validation`` = 5-minute live-parity mode.
MODE_RESEARCH = "research"
MODE_VALIDATION = "validation"
_MODE_PRESETS: Dict[str, Dict[str, Any]] = {
    MODE_RESEARCH: {"signal_timeframe": "1Day", "hmm_timeframe": "1Day"},
    MODE_VALIDATION: {"signal_timeframe": "5Min", "hmm_timeframe": "1Day"},
}


def resolve_mode_settings(mode: Optional[str]) -> Dict[str, Any]:
    """Return ``signal_timeframe`` / ``hmm_timeframe`` for a mode string.

    Unknown / empty mode returns an empty dict (caller keeps its own defaults).
    """
    if not mode:
        return {}
    key = str(mode).strip().lower()
    return dict(_MODE_PRESETS.get(key, {}))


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
        commission_pct: Optional[float] = None,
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
        mode: Optional[str] = None,
        cache_enabled: Optional[bool] = None,
        cache_dir: Optional[str] = None,
        force_refresh_cache: Optional[bool] = None,
        signal_eval_interval_minutes: Optional[int] = None,
        validation_window_days: Optional[int] = None,
        simulate_exits: bool = True,
        intraday_strategy: Optional[str] = None,
        fast_regime_only: bool = False,
    ) -> None:
        self.initial_capital = float(initial_capital)
        self.slippage_pct = float(slippage_pct)
        self.fee_per_share = float(fee_per_share)
        self.commission_per_trade = float(commission_per_trade)
        # Crypto commission: default = config.EXECUTION.crypto_commission_pct
        # for crypto runs; equities default to 0 (already covered by fee_per_share).
        if commission_pct is not None:
            self.commission_pct = float(commission_pct)
        elif config.is_crypto_market():
            self.commission_pct = float(getattr(config.EXECUTION, "crypto_commission_pct", 0.002))
        else:
            self.commission_pct = 0.0
        self.rebalance_threshold = float(rebalance_threshold)
        self.simulate_exits = bool(simulate_exits)
        if intraday_strategy is not None:
            self.intraday_strategy = str(intraday_strategy).strip().lower()
        elif (
            config.is_crypto_market()
            and getattr(config.INTRADAY, "use_intraday_orchestrator", False)
        ):
            self.intraday_strategy = str(
                getattr(config.INTRADAY, "default_strategy_mode", "orchestrated")
            ).strip().lower()
        else:
            self.intraday_strategy = ""
        self.fast_regime_only = bool(fast_regime_only)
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
        # Mode preset (research / validation). Explicit signal_timeframe /
        # hmm_timeframe still win if the caller passed them.
        mode_in = mode if mode is not None else getattr(config.BACKTEST, "mode", "") or ""
        self.mode = str(mode_in).strip().lower()
        mode_preset = resolve_mode_settings(self.mode)

        self.signal_timeframe = str(
            signal_timeframe
            if signal_timeframe is not None
            else mode_preset.get("signal_timeframe", getattr(config.BACKTEST, "signal_timeframe", "5Min"))
        )
        self.hmm_timeframe = str(
            hmm_timeframe
            if hmm_timeframe is not None
            else mode_preset.get("hmm_timeframe", getattr(config.BACKTEST, "hmm_timeframe", "1Day"))
        )
        self.intraday_bar_minutes = int(
            intraday_bar_minutes
            if intraday_bar_minutes is not None
            else getattr(config.BACKTEST, "intraday_bar_minutes", 5)
        )
        # Signal-evaluation cadence in validation mode. Default 5 = live parity.
        self.signal_eval_interval_minutes = int(
            signal_eval_interval_minutes
            if signal_eval_interval_minutes is not None
            else getattr(config.BACKTEST, "signal_eval_interval_minutes", self.intraday_bar_minutes)
        )
        self.validation_window_days = int(
            validation_window_days
            if validation_window_days is not None
            else getattr(config.BACKTEST, "validation_window_days", 0)
        )

        # OHLCV cache settings.
        self.cache_enabled = bool(
            cache_enabled
            if cache_enabled is not None
            else getattr(config.BACKTEST, "cache_enabled", True)
        )
        self.cache_dir_requested = str(
            cache_dir
            if cache_dir is not None
            else getattr(config.BACKTEST, "cache_dir", "data/backtest_cache")
        )
        self.force_refresh_cache = bool(
            force_refresh_cache
            if force_refresh_cache is not None
            else getattr(config.BACKTEST, "force_refresh_cache", False)
        )
        # BarCache will fall back to a user/tmp dir if the requested path is
        # not writable (locked iCloud parent, read-only mount, etc.). It never
        # raises here; if every fallback fails, the cache is silently disabled.
        self._bar_cache = BarCache(self.cache_dir_requested, enabled=self.cache_enabled)
        # ``cache_dir`` reflects the *effective* path (post-fallback). If the
        # cache had to be disabled entirely the requested path is kept for
        # metadata transparency. ``cache_enabled`` mirrors the live state.
        self.cache_dir = str(self._bar_cache.cache_dir)
        self.cache_enabled = bool(self._bar_cache.enabled)
        self.cache_fallback_used = bool(self._bar_cache.fallback_used)

        self.console = Console()
        # Only construct Alpaca clients lazily — tests that pass ``provided_bars`` should not require credentials.
        self._stock_data_client: Optional[StockHistoricalDataClient] = None
        self._crypto_data_client: Optional[CryptoHistoricalDataClient] = None

    @property
    def stock_data_client(self) -> StockHistoricalDataClient:
        if self._stock_data_client is None:
            self._stock_data_client = StockHistoricalDataClient(
                api_key=config.ALPACA_DATA_KEY,
                secret_key=config.ALPACA_DATA_SECRET,
            )
        return self._stock_data_client

    @property
    def crypto_data_client(self) -> CryptoHistoricalDataClient:
        if self._crypto_data_client is None:
            self._crypto_data_client = CryptoHistoricalDataClient(
                api_key=config.ALPACA_DATA_KEY,
                secret_key=config.ALPACA_DATA_SECRET,
            )
        return self._crypto_data_client

    def _bar_cache_market(self) -> str:
        return str(getattr(config, "ASSET_MARKET", "equities") or "equities").lower()

    def _bar_cache_feed_token(self) -> object:
        if config.is_crypto_market():
            return getattr(config, "ALPACA_CRYPTO_FEED", None)
        return config.ALPACA_BARS_FEED

    def _timestamped_output_dir(self, symbol: str) -> Path:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        safe = sanitize_path_component(symbol.upper())
        out = Path("backtest_logs") / f"{stamp}_{safe}"
        out.mkdir(parents=True, exist_ok=True)
        return out

    def _cache_get(self, key: BarCacheKey) -> Optional[pd.DataFrame]:
        if self.force_refresh_cache:
            return None
        return self._bar_cache.read(key)

    def _cache_put(self, key: BarCacheKey, df: pd.DataFrame) -> None:
        self._bar_cache.write(key, df)

    def fetch_daily_bars(self, symbol: str, start: datetime, end: datetime) -> pd.DataFrame:
        mkt = self._bar_cache_market()
        feed_tok = self._bar_cache_feed_token()
        key = BarCacheKey(
            symbol=symbol.upper(),
            timeframe="1Day",
            start=start,
            end=end,
            feed=feed_tok,
            market=mkt,
        )
        cached = self._cache_get(key)
        if cached is not None and not cached.empty:
            return cached
        if config.is_crypto_market():
            req = CryptoBarsRequest(
                symbol_or_symbols=symbol.upper(),
                timeframe=TimeFrame.Day,
                start=start,
                end=end,
            )
            bars = get_crypto_bars(self.crypto_data_client, req).df
        else:
            req = StockBarsRequest(
                symbol_or_symbols=symbol.upper(),
                timeframe=TimeFrame.Day,
                start=start,
                end=end,
                feed=config.ALPACA_BARS_FEED,
            )
            bars = get_stock_bars_sip_safe(self.stock_data_client, req).df
        if bars.empty:
            raise ValueError(f"No bars returned for {symbol}.")
        if isinstance(bars.index, pd.MultiIndex):
            bars = bars.droplevel("symbol")
        bars = bars.reset_index().rename(columns=str.lower)
        bars["timestamp"] = pd.to_datetime(bars["timestamp"], utc=True)
        bars = bars.sort_values("timestamp").set_index("timestamp")
        out = bars[["open", "high", "low", "close", "volume"]].astype(float)
        self._cache_put(key, out)
        return out

    def fetch_intraday_bars(
        self, symbol: str, start: datetime, end: datetime, *, minutes: Optional[int] = None
    ) -> pd.DataFrame:
        """Fetch N-minute OHLCV bars (default ``intraday_bar_minutes``)."""
        from alpaca.data.timeframe import TimeFrame as _TF, TimeFrameUnit

        m = int(minutes if minutes is not None else self.intraday_bar_minutes)
        mkt = self._bar_cache_market()
        feed_tok = self._bar_cache_feed_token()
        key = BarCacheKey(
            symbol=symbol.upper(),
            timeframe=f"{m}Min",
            start=start,
            end=end,
            feed=feed_tok,
            market=mkt,
        )
        cached = self._cache_get(key)
        if cached is not None and not cached.empty:
            return cached
        tf = _TF(m, TimeFrameUnit.Minute)
        if config.is_crypto_market():
            req = CryptoBarsRequest(
                symbol_or_symbols=symbol.upper(),
                timeframe=tf,
                start=start,
                end=end,
            )
            bars = get_crypto_bars(self.crypto_data_client, req).df
        else:
            req = StockBarsRequest(
                symbol_or_symbols=symbol.upper(),
                timeframe=tf,
                start=start,
                end=end,
                feed=config.ALPACA_BARS_FEED,
            )
            bars = get_stock_bars_sip_safe(self.stock_data_client, req).df
        if bars.empty:
            raise ValueError(f"No intraday bars returned for {symbol}.")
        if isinstance(bars.index, pd.MultiIndex):
            bars = bars.droplevel("symbol")
        bars = bars.reset_index().rename(columns=str.lower)
        bars["timestamp"] = pd.to_datetime(bars["timestamp"], utc=True)
        bars = bars.sort_values("timestamp").set_index("timestamp")
        out = bars[["open", "high", "low", "close", "volume"]].astype(float)
        self._cache_put(key, out)
        return out

    @staticmethod
    def _daily_from_intraday(intraday: pd.DataFrame) -> pd.DataFrame:
        """Aggregate intraday OHLCV into UTC-normalized daily bars.

        Used in tests and as a defensive fallback when the caller passes only
        intraday data. For **equities**, Alpaca daily session aggregation follows
        RTH; for **crypto** (``ASSET_MARKET=crypto``), use UTC calendar-day buckets
        so regime features match live Alpaca crypto dailies.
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

    def _safe_state(
        self,
        regime_id: int,
        confidence: float,
        probs: np.ndarray,
        regime_name: Optional[str] = None,
    ) -> RegimeState:
        label = regime_name if regime_name else f"REGIME_{regime_id}"
        return RegimeState(
            label=str(label),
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
        regime_name: Optional[str] = None,
        *,
        orchestrator: Optional[StrategyOrchestrator] = None,
    ) -> Tuple[float, str, Optional[float], Optional[float]]:
        """Return (target_alloc, strategy_name, stop_price, take_profit_price).

        The trailing stop / TP entries are taken from the strategy signal so
        the backtester can simulate intra-bar exits (P1-8). They may be
        ``None`` if the strategy didn't emit them.
        """
        if orchestrator is not None:
            orch = orchestrator
        else:
            orch = StrategyOrchestrator(list(regime_infos))
        rs = self._safe_state(regime_id, confidence, probs, regime_name=regime_name)
        sig = orch.generate_signals(
            symbols=["SYMBOL"],
            bars={"SYMBOL": bars_until_now},
            regime_state=rs,
            is_flickering=False,
            current_allocations_pct=None,
        )
        if not sig:
            return 0.0, "FLAT", None, None
        signal = sig[0]
        target = float(signal.position_size_pct) * float(signal.leverage)
        stop_px = getattr(signal, "stop_loss", None)
        tp_px = getattr(signal, "take_profit", None)
        try:
            stop_f = float(stop_px) if stop_px not in (None, "", 0, 0.0) else None
        except (TypeError, ValueError):
            stop_f = None
        try:
            tp_f = float(tp_px) if tp_px not in (None, "", 0, 0.0) else None
        except (TypeError, ValueError):
            tp_f = None
        return float(max(0.0, target)), signal.strategy_name, stop_f, tp_f

    def _exec_rebalance(
        self,
        cash: float,
        shares: float,
        price: float,
        target_alloc: float,
        *,
        range_pct: float = 0.0,
        forced_exec_price: Optional[float] = None,
    ) -> Tuple[float, float, Dict[str, Any]]:
        """Move shares to ``target_alloc`` of (cash + shares*price).

        ``forced_exec_price`` overrides the slippage-adjusted price (used by
        intra-bar stop/TP fills which execute at the configured stop/TP level
        plus a one-sided slippage).
        """
        equity = cash + float(shares) * price
        raw_target = (equity * target_alloc / price) if price > 0 else 0.0
        if self.fractional_shares:
            target_shares: float = float(raw_target)
        else:
            target_shares = float(int(raw_target))
        delta = target_shares - float(shares)
        traded = abs(delta) > 1e-9
        slip = float(self.slippage_pct) + float(config.BACKTEST.slippage_range_mult) * max(0.0, float(range_pct))
        if forced_exec_price is not None:
            exec_price = float(forced_exec_price)
            # Stop / TP fills still pay one-sided slippage in the adverse direction.
            adj = float(self.slippage_pct)
            exec_price = exec_price * (1.0 - adj) if delta < 0 else exec_price * (1.0 + adj)
        else:
            exec_price = price * (1.0 + slip) if delta > 0 else price * (1.0 - slip)
        cash -= delta * exec_price
        notional_traded = abs(delta) * exec_price
        fees = 0.0
        if traded:
            fees = (
                abs(delta) * self.fee_per_share
                + self.commission_per_trade
                + notional_traded * float(self.commission_pct)
            )
            cash -= fees
        return cash, target_shares, {
            "delta_shares": float(delta),
            "exec_price": float(exec_price),
            "fees": float(fees),
            "target_shares": float(target_shares),
            "notional_traded": float(notional_traded),
            "commission_pct_applied": float(self.commission_pct),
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
        active_stop: Optional[float] = None
        active_tp: Optional[float] = None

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

            orchestrator = StrategyOrchestrator(list(regime_infos))

            for i in range(is_end, oos_end):
                ts = valid_idx[i]
                row = bars.loc[ts]
                open_px = float(row["open"])
                high_px = float(row["high"])
                low_px = float(row["low"])
                close_px = float(row["close"])

                rng_pct = float(abs(high_px - low_px) / max(abs(open_px), 1e-9))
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
                            "exit_reason": pending_meta.get("exit_reason", "rebalance"),
                            **exec_meta,
                        }
                    )
                    current_alloc = pending_target
                    pending_target = None
                    pending_meta = {}

                # P1-8: intra-bar stop or take-profit fill on the same bar.
                # When the bar's [low, high] range crosses the active stop or TP,
                # liquidate immediately at that level (with one-sided slippage)
                # and clear the active levels for the rest of the bar.
                if self.simulate_exits and shares > 0 and (active_stop is not None or active_tp is not None):
                    exit_price: Optional[float] = None
                    exit_reason: Optional[str] = None
                    if active_stop is not None and low_px <= float(active_stop):
                        exit_price = float(active_stop)
                        exit_reason = "stop"
                    elif active_tp is not None and high_px >= float(active_tp):
                        exit_price = float(active_tp)
                        exit_reason = "take_profit"
                    if exit_price is not None:
                        cash, shares, exec_meta = self._exec_rebalance(
                            cash, shares, exit_price, 0.0, range_pct=rng_pct, forced_exec_price=exit_price
                        )
                        trades.append(
                            {
                                "timestamp": ts,
                                "symbol": symbol,
                                "target_allocation": 0.0,
                                "prev_allocation": current_alloc,
                                "confidence": 0.0,
                                "regime_id": -1,
                                "regime_name": "EXIT",
                                "strategy_name": "EXIT",
                                "exit_reason": exit_reason,
                                **exec_meta,
                            }
                        )
                        current_alloc = 0.0
                        active_stop = None
                        active_tp = None
                        if exit_reason == "stop":
                            orchestrator.record_stop_out(
                                symbol, bar_time=pd.Timestamp(ts).to_pydatetime()
                            )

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
                regime_name = next(
                    (r.regime_name for r in regime_infos if r.regime_id == regime_id),
                    f"REGIME_{regime_id}",
                )
                target_alloc, strategy_name, stop_px, tp_px = self._allocation_for_regime(
                    regime_id,
                    regime_infos,
                    bars.loc[:ts],
                    probs,
                    confidence,
                    regime_name=regime_name,
                    orchestrator=orchestrator,
                )

                if allocation_delta_exceeds_rebalance(current_alloc_now, target_alloc, self.rebalance_threshold):
                    pending_target = float(target_alloc)
                    pending_meta = {
                        "confidence": confidence,
                        "regime_id": regime_id,
                        "regime_name": regime_name,
                        "strategy_name": strategy_name,
                        "exit_reason": "rebalance",
                    }
                    # Refresh active stop/TP whenever a fresh signal is captured.
                    if target_alloc > 0:
                        active_stop = stop_px
                        active_tp = tp_px
                    else:
                        active_stop = None
                        active_tp = None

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
        replay_start: Optional[pd.Timestamp] = None,
    ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """5m-execution walk-forward.

        - HMM is fit/inferred on daily features only (same as live).
        - Intraday signals at timestamp ``t`` use only intraday bars ≤ ``t`` and
          the regime predicted from daily features strictly *before* ``t`` (i.e.
          the prior closed daily bar). This rules out look-ahead from the same
          day's later 5-minute bars or the daily close that will eventually
          contain them.
        - Trades fill at the next 5-minute bar's open (``fill_delay_bars`` =1).
        - When ``replay_start`` is provided, walk-forward folds whose OOS window
          ends strictly before ``replay_start`` are skipped — the daily span
          still drives HMM warmup, but only folds overlapping the intraday
          replay produce trades. No look-ahead is introduced: the daily training
          slice for each fold is always strictly prior to its own OOS span.
        """
        if intraday_bars.empty:
            raise ValueError("No intraday bars provided.")
        if daily_bars.empty:
            raise ValueError("No daily bars provided for HMM.")

        # Daily feature pipeline drives HMM training and walk-forward window
        # boundaries — same as the legacy path.
        full_features_raw, full_logret_raw = build_hmm_feature_matrix(
            daily_bars, zscore_window=config.HMM.feature_zscore_window
        )
        full_features, full_logret = dropna_features_and_return(full_features_raw, full_logret_raw)
        if full_features.empty and len(full_features_raw.columns) > 0:
            all_nan_cols = [str(c) for c in full_features_raw.columns if int(full_features_raw[c].notna().sum()) == 0]
            if all_nan_cols and len(all_nan_cols) < len(full_features_raw.columns):
                reduced_features_raw = full_features_raw.drop(columns=all_nan_cols)
                full_features, full_logret = dropna_features_and_return(reduced_features_raw, full_logret_raw)
        valid_idx = full_features.index
        warmup_needed = int(self.train_window + self.test_window)
        available = int(len(valid_idx))
        if full_features.empty or available < warmup_needed:
            daily_span_first = daily_bars.index[0] if len(daily_bars.index) else None
            daily_span_last = daily_bars.index[-1] if len(daily_bars.index) else None
            replay_repr = (
                pd.Timestamp(replay_start).isoformat() if replay_start is not None else "unset"
            )
            raise ValueError(
                "Daily HMM warmup is too short for the requested IS/OOS windows. "
                f"replay_start={replay_repr}, "
                f"warmup_needed={warmup_needed} daily feature bars "
                f"(train_window={int(self.train_window)} + test_window={int(self.test_window)}), "
                f"available_daily_feature_bars={available}, "
                f"daily_input_rows={int(len(daily_bars))}, "
                f"daily_input_span=[{daily_span_first}..{daily_span_last}], "
                f"zscore_window={int(config.HMM.feature_zscore_window)}. "
                "Suggestions: pass an earlier --start (so HMM has more daily warmup), "
                "or reduce --train-window / --test-window (config.BACKTEST.train_window / test_window), "
                "or set a smaller HMM zscore_window (config.HMM.feature_zscore_window). "
                "Note: --validation-window-days only narrows the intraday replay; "
                "the daily span must remain long enough for HMM warmup + train + test."
            )

        intraday_idx = pd.DatetimeIndex(intraday_bars.index)
        if intraday_idx.tz is None:
            intraday_bars = intraday_bars.copy()
            intraday_bars.index = intraday_idx.tz_localize(timezone.utc)
        else:
            intraday_bars = (
                intraday_bars.tz_convert(timezone.utc)
                if hasattr(intraday_bars, "tz_convert")
                else intraday_bars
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
        active_stop: Optional[float] = None
        active_tp: Optional[float] = None

        ind_cfg = config.STRATEGY.indicators
        min_intraday_rows = int(ind_cfg.min_ohlcv_bars)

        # Cadence gate: in 5Min validation default this is 5 (=evaluate every bar
        # ⇒ live parity). Larger values throttle the strategy call. Equity is
        # always tracked per-bar.
        eval_every = max(1, int(self.signal_eval_interval_minutes) // max(1, int(self.intraday_bar_minutes)))

        # Pre-build a daily normalized index lookup for O(1) prior-daily-feature
        # selection per intraday timestamp.
        daily_norm = full_features.index.normalize()
        daily_arr = full_features.to_numpy(dtype=float)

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
            regime_name_by_id = {r.regime_id: r.regime_name for r in regime_infos}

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
            day_end = (
                pd.Timestamp(oos_end_ts).tz_convert(timezone.utc).normalize()
                + pd.Timedelta(days=1)
            )
            # Skip folds whose OOS span ends strictly before replay_start.
            # The HMM training daily slice is always strictly prior to its OOS
            # span, so this only filters which folds *replay* — it never lets a
            # fold peek at intraday data outside its OOS window.
            if replay_start is not None:
                rs_ts = pd.Timestamp(replay_start)
                if rs_ts.tz is None:
                    rs_ts = rs_ts.tz_localize(timezone.utc)
                else:
                    rs_ts = rs_ts.tz_convert(timezone.utc)
                if day_end <= rs_ts.normalize():
                    window_start += self.step_size
                    continue
            mask = (intraday_bars.index >= day_start) & (intraday_bars.index < day_end)
            window_intraday = intraday_bars.loc[mask]
            if window_intraday.empty:
                window_start += self.step_size
                continue

            # Locate the position of the first window bar in the full intraday
            # index — lets us substitute positional slices for label-based ones
            # in the hot loop.
            try:
                base_pos = int(intraday_bars.index.get_loc(window_intraday.index[0]))
            except KeyError:
                base_pos = int(intraday_bars.index.searchsorted(window_intraday.index[0]))

            window_idx = window_intraday.index
            window_open = window_intraday["open"].to_numpy(dtype=float)
            window_high = window_intraday["high"].to_numpy(dtype=float)
            window_low = window_intraday["low"].to_numpy(dtype=float)
            window_close = window_intraday["close"].to_numpy(dtype=float)

            # Per-day regime cache. Daily HMM features only update at daily
            # close, so the regime for all 5-minute bars on day D is constant
            # (it derives from features strictly before D).
            day_regime_cache: Dict[pd.Timestamp, Dict[str, Any]] = {}

            for i in range(len(window_idx)):
                ts = window_idx[i]
                open_px = float(window_open[i])
                high_px = float(window_high[i])
                low_px = float(window_low[i])
                close_px = float(window_close[i])
                rng_pct = float(abs(high_px - low_px) / max(abs(open_px), 1e-9))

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
                            "exit_reason": pending_meta.get("exit_reason", "rebalance"),
                            **exec_meta,
                        }
                    )
                    current_alloc = pending_target
                    pending_target = None
                    pending_meta = {}

                # P1-8: intra-bar stop/TP fill.
                if self.simulate_exits and shares > 0 and (active_stop is not None or active_tp is not None):
                    exit_price = None
                    exit_reason = None
                    if active_stop is not None and low_px <= float(active_stop):
                        exit_price = float(active_stop)
                        exit_reason = "stop"
                    elif active_tp is not None and high_px >= float(active_tp):
                        exit_price = float(active_tp)
                        exit_reason = "take_profit"
                    if exit_price is not None:
                        cash, shares, exec_meta = self._exec_rebalance(
                            cash, shares, exit_price, 0.0, range_pct=rng_pct, forced_exec_price=exit_price
                        )
                        trades.append(
                            {
                                "timestamp": ts,
                                "symbol": symbol,
                                "target_allocation": 0.0,
                                "prev_allocation": current_alloc,
                                "confidence": 0.0,
                                "regime_id": -1,
                                "regime_name": "EXIT",
                                "strategy_name": "EXIT",
                                "exit_reason": exit_reason,
                                **exec_meta,
                            }
                        )
                        current_alloc = 0.0
                        active_stop = None
                        active_tp = None
                        if exit_reason == "stop":
                            orchestrator.record_stop_out(
                                symbol, bar_time=pd.Timestamp(ts).to_pydatetime()
                            )

                equity = cash + shares * close_px
                current_alloc_now = (shares * close_px / equity) if equity != 0 else 0.0

                # Cadence gate: only evaluate strategy every ``eval_every`` bars.
                # Bar 0 of every fold always evaluates so we don't lose the
                # first-bar signal under e.g. 30-minute cadence.
                if eval_every > 1 and (i % eval_every) != 0:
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

                # Daily regime as of strictly-prior closed daily bar (no look-ahead).
                # Cache result per ts_day to avoid repeated HMM prediction passes.
                ts_day = pd.Timestamp(ts).tz_convert(timezone.utc).normalize()
                cached = day_regime_cache.get(ts_day)
                if cached is None:
                    # Number of daily feature rows strictly before this day.
                    prior_n = int(daily_norm.searchsorted(ts_day, side="left"))
                    if prior_n < 2:
                        day_regime_cache[ts_day] = {"insufficient": True}
                        cached = day_regime_cache[ts_day]
                    else:
                        probs_full = hmm.predict_regime_proba(daily_arr[:prior_n])
                        probs = probs_full[-1]
                        regime_id = int(np.argmax(probs))
                        if id_map:
                            regime_id = int(id_map.get(regime_id, regime_id))
                        cached = {
                            "insufficient": False,
                            "probs": probs,
                            "regime_id": regime_id,
                        }
                        day_regime_cache[ts_day] = cached

                if cached.get("insufficient"):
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

                probs = cached["probs"]
                regime_id = int(cached["regime_id"])
                # Misclassification noise must remain per-bar (random) — apply
                # after the per-day deterministic id is loaded.
                if misclassification_noise_pct > 0.0 and rng.random() < float(misclassification_noise_pct):
                    others = [j for j in range(len(regime_infos)) if j != regime_id]
                    if others:
                        regime_id = int(rng.choice(others))
                confidence = float(probs[regime_id]) if regime_id < len(probs) else float(np.max(probs))
                regime_name = regime_name_by_id.get(regime_id, f"REGIME_{regime_id}")

                # 5-minute bar history fed into strategy — STRICTLY ≤ current ts.
                pos = base_pos + i
                bar_history_len = pos + 1
                if bar_history_len < min_intraday_rows:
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
                # Match live bar_history retention (main.py tail(5000)).
                bar_start = max(0, bar_history_len - 5000)
                bar_history = intraday_bars.iloc[bar_start:bar_history_len]

                rs = self._safe_state(regime_id, confidence, probs, regime_name=regime_name)
                signals = orchestrator.generate_signals(
                    symbols=[symbol],
                    bars={symbol: bar_history},
                    regime_state=rs,
                    is_flickering=False,
                    current_allocations_pct=None,
                )
                signal_stop: Optional[float] = None
                signal_tp: Optional[float] = None
                if signals:
                    sig = signals[0]
                    target_alloc = float(max(0.0, float(sig.position_size_pct) * float(sig.leverage)))
                    strategy_name = sig.strategy_name
                    raw_stop = getattr(sig, "stop_loss", None)
                    raw_tp = getattr(sig, "take_profit", None)
                    try:
                        signal_stop = float(raw_stop) if raw_stop not in (None, "", 0, 0.0) else None
                    except (TypeError, ValueError):
                        signal_stop = None
                    try:
                        signal_tp = float(raw_tp) if raw_tp not in (None, "", 0, 0.0) else None
                    except (TypeError, ValueError):
                        signal_tp = None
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
                        "exit_reason": "rebalance",
                    }
                    if target_alloc > 0:
                        active_stop = signal_stop
                        active_tp = signal_tp
                    else:
                        active_stop = None
                        active_tp = None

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
        risk_rejection_rows: List[Dict[str, Any]] = []
        if config.is_crypto_market() and is_intraday and int(self.validation_window_days) == 0:
            sug = int(getattr(config.BACKTEST, "crypto_suggested_validation_window_days", 14) or 14)
            logger.info(
                "backtest crypto 24/7: ~%d 5m bars per calendar day (vs ~78 for a US RTH equity session); "
                "validation_window_days=0 runs the full intraday span (large). "
                "Consider setting BACKTEST.validation_window_days (e.g. ~%d) to window validation.",
                int(getattr(config, "BACKTEST_CRYPTO_5M_BARS_PER_CALENDAR_DAY", 288)),
                sug,
            )

        # Effective intraday fetch window: in validation mode the user can ask
        # for a trailing N-day slice (daily HMM warmup still uses full range).
        intraday_start = start
        replay_start_ts: Optional[pd.Timestamp] = None
        if is_intraday and self.validation_window_days and self.validation_window_days > 0:
            try:
                rs = pd.Timestamp(end) - pd.Timedelta(days=int(self.validation_window_days))
                intraday_start = rs.to_pydatetime() if hasattr(rs, "to_pydatetime") else rs
                replay_start_ts = pd.Timestamp(rs)
            except Exception:
                intraday_start = start
                replay_start_ts = None

        # Auto-extend the daily fetch start backwards so HMM has enough warmup
        # to satisfy at least one IS/OOS fold ending inside the requested span.
        # Required daily feature bars ≥ train_window + test_window; raw bars must
        # add the z-score warmup (NaN tail) plus a small safety margin. We do
        # this even outside validation mode when the requested range is too
        # short — the previous behaviour silently crashed mid-run.
        daily_start = start
        warmup_needed_bars = int(self.train_window + self.test_window)
        zscore_warmup = int(getattr(config.HMM, "feature_zscore_window", 252))
        required_daily_bars = warmup_needed_bars + zscore_warmup + 32
        # ~252 trading days / 365 calendar days → multiply trading-day budget by
        # ~1.5× to land safely on a calendar window even with weekends/holidays.
        required_calendar_days = int(required_daily_bars * 1.5)
        try:
            span_calendar = (pd.Timestamp(end) - pd.Timestamp(start)).days
        except Exception:
            span_calendar = 0
        if is_intraday and span_calendar < required_calendar_days and provided_bars is None:
            extended = pd.Timestamp(end) - pd.Timedelta(days=required_calendar_days)
            daily_start = extended.to_pydatetime() if hasattr(extended, "to_pydatetime") else extended

        if is_intraday:
            # Daily bars drive HMM; intraday bars drive strategy/execution.
            daily_bars = (
                provided_bars.copy()
                if provided_bars is not None
                else self.fetch_daily_bars(symbol, daily_start, end)
            )
            intraday_bars = (
                provided_intraday_bars.copy()
                if provided_intraday_bars is not None
                else self.fetch_intraday_bars(symbol, intraday_start, end)
            )
            # When the caller supplies their own intraday frame, treat its first
            # timestamp as the authoritative replay_start. The caller has
            # already chosen the replay scope; validation_window_days has no
            # additional effect here (and recording its value in metadata is
            # enough). This keeps pre-existing test fixtures that supply
            # ``provided_intraday_bars`` working unchanged.
            effective_replay_start = replay_start_ts
            if provided_intraday_bars is not None and not intraday_bars.empty:
                effective_replay_start = pd.Timestamp(intraday_bars.index[0])
            if self.intraday_strategy:
                from backtest.intraday_discrete_runner import run_intraday_discrete_walk_forward

                eq_df, trades_df, regime_df, discrete_meta = run_intraday_discrete_walk_forward(
                    symbol=symbol,
                    intraday_bars=intraday_bars,
                    daily_bars=daily_bars,
                    train_window=self.train_window,
                    test_window=self.test_window,
                    step_size=self.step_size,
                    initial_capital=self.initial_capital,
                    commission_pct=self.commission_pct,
                    slippage_pct=self.slippage_pct,
                    fill_delay_bars=self.fill_delay_bars,
                    strategy_mode=self.intraday_strategy,
                    fast_regime_only=self.fast_regime_only,
                    signal_eval_interval_minutes=self.signal_eval_interval_minutes,
                    intraday_bar_minutes=self.intraday_bar_minutes,
                    replay_start=effective_replay_start,
                    random_seed=random_seed,
                )
                cleaned_discrete_meta = dict(discrete_meta or {})
                risk_rejection_rows = list(cleaned_discrete_meta.pop("risk_rejection_rows", []) or [])
                self._last_discrete_meta = cleaned_discrete_meta
            else:
                eq_df, trades_df, regime_df = self._run_walk_forward_intraday(
                    symbol=symbol,
                    intraday_bars=intraday_bars,
                    daily_bars=daily_bars,
                    shuffle_regimes=shuffle_regimes,
                    random_seed=random_seed,
                    misclassification_noise_pct=misclassification_noise_pct,
                    replay_start=effective_replay_start,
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
            if not regime_df.empty:
                choices = regime_df["target_allocation"].dropna().to_numpy()
            else:
                choices = np.array([0.0, 0.6, 1.0])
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
        trade_log_df = trades_df if not trades_df.empty else pd.DataFrame(columns=["timestamp"])
        trade_log_df.to_csv(out_dir / "trade_log.csv", index=False)
        regime_df.to_csv(out_dir / "regime_history.csv", index=False)
        benchmark_df.to_csv(out_dir / "benchmark_comparison.csv", index=False)
        if self.intraday_strategy:
            write_risk_rejection_log_csv(out_dir, risk_rejection_rows)

        # Capture timeframe metadata so consumers can tell which path produced
        # the run (daily-only vs. live-parity intraday + daily HMM).
        live_parity = bool(
            is_intraday
            and int(self.signal_eval_interval_minutes) == int(self.intraday_bar_minutes)
        )
        run_meta = {
            "asset_market": str(getattr(config, "ASSET_MARKET", "equities")),
            "regime_daily_utc": bool(getattr(config, "REGIME_DAILY_CLOSES_UTC", False)),
            "approx_5m_bars_per_calendar_day": (
                int(getattr(config, "BACKTEST_CRYPTO_5M_BARS_PER_CALENDAR_DAY", 288))
                if config.is_crypto_market()
                else None
            ),
            "symbol": symbol.upper(),
            "mode": self.mode or ("validation" if is_intraday else "research"),
            "signal_timeframe": self.signal_timeframe,
            "hmm_timeframe": self.hmm_timeframe,
            "intraday_bar_minutes": self.intraday_bar_minutes if is_intraday else None,
            "signal_eval_interval_minutes": (
                int(self.signal_eval_interval_minutes) if is_intraday else None
            ),
            "execution_cadence": (
                f"{self.intraday_bar_minutes}m" if is_intraday else "1D"
            ),
            "live_parity": live_parity,
            "validation_window_days": int(self.validation_window_days) if is_intraday else 0,
            "replay_start": (
                pd.Timestamp(replay_start_ts).isoformat() if (is_intraday and replay_start_ts is not None) else None
            ),
            "intraday_fetch_window": (
                {
                    "start": pd.Timestamp(intraday_start).isoformat(),
                    "end": pd.Timestamp(end).isoformat(),
                    "rows": int(len(intraday_bars)),
                }
                if is_intraday else None
            ),
            "daily_warmup_window": (
                {
                    "start": pd.Timestamp(daily_start).isoformat(),
                    "end": pd.Timestamp(end).isoformat(),
                    "rows": int(len(bars)) if is_intraday else None,
                    "extended_back_calendar_days": int(
                        max(0, (pd.Timestamp(start) - pd.Timestamp(daily_start)).days)
                    ),
                }
                if is_intraday else None
            ),
            "intraday_strategy": self.intraday_strategy or None,
            "enabled_strategies": list(getattr(config.INTRADAY, "enabled_strategies", ())),
            "fast_regime_only": bool(self.fast_regime_only),
            "discrete_engine": getattr(self, "_last_discrete_meta", None),
            "cache": {
                "enabled": bool(self.cache_enabled),
                "dir": str(self.cache_dir),
                "requested_dir": str(getattr(self, "cache_dir_requested", self.cache_dir)),
                "fallback_used": bool(getattr(self, "cache_fallback_used", False)),
                "force_refresh": bool(self.force_refresh_cache),
            },
            "fractional_shares": bool(self.fractional_shares),
            "initial_capital": float(self.initial_capital),
            "rebalance_threshold": float(self.rebalance_threshold),
            "simulate_exits": bool(self.simulate_exits),
            "commission_pct": float(self.commission_pct),
            "fee_per_share": float(self.fee_per_share),
            "train_window_daily_bars": int(self.train_window),
            "test_window_daily_bars": int(self.test_window),
            "step_size_daily_bars": int(self.step_size),
            "started_at_utc": datetime.now(timezone.utc).isoformat(),
            "n_equity_rows": int(len(eq_df)),
            "n_trades": int(len(trades_df)),
        }
        if self.intraday_strategy and isinstance(run_meta.get("discrete_engine"), dict):
            strategy_diag = dict(run_meta["discrete_engine"].get("strategy_diagnostics") or {})
            run_meta["strategy_diagnostics"] = strategy_diag
            write_strategy_filter_attribution_csv(str(out_dir), strategy_diag)
            gross_pnl = float(trades_df.get("gross_pnl", pd.Series(dtype=float)).sum()) if not trades_df.empty else 0.0
            fees = float(trades_df.get("fees", pd.Series(dtype=float)).sum()) if not trades_df.empty else 0.0
            net_pnl = float(trades_df.get("net_pnl", pd.Series(dtype=float)).sum()) if not trades_df.empty else 0.0
            if "net_pnl" in trades_df.columns and not trades_df.empty:
                winners = trades_df[trades_df["net_pnl"] > 0]
                losers = trades_df[trades_df["net_pnl"] < 0]
            else:
                winners = pd.DataFrame()
                losers = pd.DataFrame()
            avg_trade_net = net_pnl / float(len(trades_df)) if len(trades_df) else 0.0
            fee_drag_ratio = fees / abs(gross_pnl) if abs(gross_pnl) > 1e-9 else 0.0
            final_equity = float(eq_df["equity"].iloc[-1]) if "equity" in eq_df.columns and len(eq_df) else 0.0
            net_win_rate = (
                float((trades_df["net_pnl"] > 0).mean())
                if "net_pnl" in trades_df.columns and len(trades_df)
                else 0.0
            )
            stop_count = (
                int((trades_df.get("exit_reason") == "stop").sum())
                if "exit_reason" in trades_df.columns
                else 0
            )
            take_profit_count = (
                int((trades_df.get("exit_reason") == "take_profit").sum())
                if "exit_reason" in trades_df.columns
                else 0
            )
            required_edge_pct = (
                float(self.commission_pct) * 2.0 * float(config.RISK.min_expected_edge_vs_fees)
            )
            run_meta["strategy_quality"] = {
                "commission_pct": float(self.commission_pct),
                "required_edge_pct": required_edge_pct,
                "final_equity": final_equity,
                "gross_pnl": gross_pnl,
                "fees": fees,
                "fee_drag_ratio": fee_drag_ratio,
                "net_pnl": net_pnl,
                "trade_count": int(len(trades_df)),
                "net_win_rate": net_win_rate,
                "profit_factor": float(metrics.get("profit_factor", 0.0)),
                "average_trade_net": avg_trade_net,
                "average_winner": float(winners["net_pnl"].mean()) if not winners.empty else 0.0,
                "average_loser": float(losers["net_pnl"].mean()) if not losers.empty else 0.0,
                "stop_count": stop_count,
                "take_profit_count": take_profit_count,
                "same_bar_exits": int(run_meta["discrete_engine"].get("same_bar_exits", 0)),
                "max_drawdown": float(metrics.get("max_drawdown_pct", 0.0)) / 100.0,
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
    t.add_row(
        "IS/OOS/Step",
        f"{config.BACKTEST.train_window}/{config.BACKTEST.test_window}/{config.BACKTEST.step_size}",
    )
    t.add_row("Signal Timeframe", str(getattr(config.BACKTEST, "signal_timeframe", "1Day")))
    t.add_row("HMM Timeframe", str(getattr(config.BACKTEST, "hmm_timeframe", "1Day")))
    t.add_row("Compare Benchmarks", "Yes" if compare else "No")
    c.print(t)
