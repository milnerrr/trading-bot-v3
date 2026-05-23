"""Runtime entrypoint: broker/data/HMM/risk orchestrated event loop."""

from __future__ import annotations

import argparse
import json
import logging
import os
import signal
import sys
import time
import traceback
from dataclasses import asdict
from datetime import datetime, timedelta, timezone
from queue import Empty, Queue
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from ta.volatility import AverageTrueRange

import config
from broker.alpaca_client import AlpacaClient
from broker.order_executor import BrokerOrderExecutor
from broker.position_manager import BrokerPositionManager
from core.intraday_orchestrator import IntradayOrchestrator
from core.regime_strategies import StrategyOrchestrator
from data.feature_engineering import build_hmm_feature_matrix, dropna_features_and_return
from data.market_data import MarketDataClient
from hmm_engine import VolatilityHmmEngine
from logger import TradeLogger
from monitoring.dashboard import RichDashboardState, write_dashboard_state
from monitoring.logger import MonitoringContext, MonitoringLogger
from monitoring.notifier import EventNotifier
from notifier import Notifier
from risk_manager import PortfolioState, PositionState, RiskManager

LOG_FORMAT = "%(asctime)s [%(levelname)s] %(name)s: %(message)s"
LOG_DATEFMT = "%Y-%m-%d %H:%M:%S"
LOG_DIR = os.path.join(os.path.dirname(__file__), "data", "logs")
MODEL_PATH = os.path.join(os.path.dirname(__file__), config.HMM.model_dir, "volatility_hmm.pkl")
STATE_SNAPSHOT_PATH = os.path.join(os.path.dirname(__file__), "state_snapshot.json")
DASHBOARD_STATE_PATH = os.path.join(os.path.dirname(__file__), "data", "monitoring", "dashboard_state.json")

# Soft stop/TP heartbeat evaluator. Runs from the main loop regardless of
# bar arrival, so soft exits still fire when the live bar feed is paused/quiet
# (e.g. websocket gap, off-watchlist symbol still in soft_stops).
HEARTBEAT_SOFT_EXIT_SECONDS = 30
# Regime-only poll cadence for HMM training-symbol daily updates when the
# regime proxy (e.g. SPY) is not in the live watchlist.
HEARTBEAT_REGIME_POLL_SECONDS = 600

logger = logging.getLogger(__name__)
assessment_logger = logging.getLogger("bot.assessment")


def parse_enabled_strategies_arg(raw: Optional[str]) -> Optional[List[str]]:
    if raw is None:
        return None
    out = [s.strip().lower() for s in str(raw).split(",") if s.strip()]
    valid = {"ema_momentum", "vwap_mr", "bb_squeeze", "donchian_breakout"}
    bad = [s for s in out if s not in valid]
    if bad:
        raise ValueError(f"Unsupported strategy id(s) in --enabled-strategies: {', '.join(bad)}")
    return out


def parse_bool_cli_arg(raw: Any) -> bool:
    """Accept bare boolean flags and explicit true/false values from sweep scripts."""
    if isinstance(raw, bool):
        return raw
    val = str(raw).strip().lower()
    if val in ("1", "true", "yes", "on"):
        return True
    if val in ("0", "false", "no", "off"):
        return False
    raise argparse.ArgumentTypeError(f"expected true/false value, got {raw!r}")


def refresh_intraday_config_aliases() -> None:
    """Refresh modules that cache ``config.INTRADAY`` via from-import aliases."""
    import core.intraday_orchestrator as intraday_orchestrator_mod
    import core.intraday_strategies.bb_squeeze as bb_squeeze_mod
    import core.intraday_strategies.donchian_breakout as donchian_breakout_mod
    import core.intraday_strategies.ema_momentum as ema_momentum_mod
    import core.intraday_strategies.vwap_mr as vwap_mr_mod

    intraday_orchestrator_mod.INTRADAY_CFG = config.INTRADAY
    bb_squeeze_mod.INTRADAY_CFG = config.INTRADAY
    donchian_breakout_mod.INTRADAY_CFG = config.INTRADAY
    ema_momentum_mod.INTRADAY_CFG = config.INTRADAY
    vwap_mr_mod.INTRADAY_CFG = config.INTRADAY


def apply_intraday_cli_overrides(args: argparse.Namespace) -> None:
    refresh_intraday_config_aliases()

    if args.vwap_zscore_entry is not None:
        config.INTRADAY.vwap_mr.zscore_entry = float(args.vwap_zscore_entry)
    if args.vwap_adx_max is not None:
        config.INTRADAY.vwap_mr.adx_max = float(args.vwap_adx_max)
    if args.vwap_atr_stop_multiple is not None:
        config.INTRADAY.vwap_mr.atr_stop_multiple = float(args.vwap_atr_stop_multiple)
    if args.vwap_atr_pause_multiple is not None:
        config.INTRADAY.vwap_mr.atr_pause_multiple = float(args.vwap_atr_pause_multiple)
    if args.vwap_tp_mode is not None:
        config.INTRADAY.vwap_mr.tp_mode = str(args.vwap_tp_mode).strip().lower()
    if args.vwap_fixed_tp_atr_multiple is not None:
        config.INTRADAY.vwap_mr.fixed_tp_atr_multiple = float(args.vwap_fixed_tp_atr_multiple)
    if args.vwap_cooldown_bars is not None:
        config.INTRADAY.vwap_mr.cooldown_bars_after_stop = int(args.vwap_cooldown_bars)

    if args.ema_adx_min is not None:
        config.INTRADAY.ema_momentum.adx_min = float(args.ema_adx_min)
    if args.ema_volume_multiple is not None:
        config.INTRADAY.ema_momentum.volume_multiple = float(args.ema_volume_multiple)
    if args.ema_atr_stop_multiple is not None:
        config.INTRADAY.ema_momentum.atr_stop_multiple = float(args.ema_atr_stop_multiple)
    if args.ema_atr_tp_multiple is not None:
        config.INTRADAY.ema_momentum.atr_tp_multiple = float(args.ema_atr_tp_multiple)
    if args.ema_cooldown_bars is not None:
        config.INTRADAY.ema_momentum.cooldown_bars_after_stop = int(args.ema_cooldown_bars)
    if getattr(args, "ema_allow_bear_bounce", None) is not None:
        raw = str(args.ema_allow_bear_bounce).strip().lower()
        config.INTRADAY.ema_momentum.allow_bear_bounce = raw in ("1", "true", "yes", "on")

    bb_cfg = config.INTRADAY.bb_keltner_squeeze
    if args.bb_period is not None:
        bb_cfg.bb_period = int(args.bb_period)
    if args.bb_stddev is not None:
        bb_cfg.bb_stddev = float(args.bb_stddev)
    if args.kc_period is not None:
        bb_cfg.kc_period = int(args.kc_period)
    if args.kc_atr_multiple is not None:
        bb_cfg.kc_atr_multiple = float(args.kc_atr_multiple)
    if args.bb_rsi_min is not None:
        bb_cfg.rsi_min = float(args.bb_rsi_min)
    if args.bb_volume_multiple is not None:
        bb_cfg.volume_multiple = float(args.bb_volume_multiple)
    if args.bb_min_atr_pct is not None:
        bb_cfg.min_atr_pct = float(args.bb_min_atr_pct)
    if args.bb_atr_stop_multiple is not None:
        bb_cfg.atr_stop_multiple = float(args.bb_atr_stop_multiple)
    if args.bb_atr_tp_multiple is not None:
        bb_cfg.atr_tp_multiple = float(args.bb_atr_tp_multiple)
    if args.bb_cooldown_bars is not None:
        bb_cfg.cooldown_bars_after_stop = int(args.bb_cooldown_bars)
    if args.bb_max_hold_bars is not None:
        bb_cfg.max_hold_bars = int(args.bb_max_hold_bars)
    if bool(getattr(args, "bb_require_close_above_prior_high", False)):
        bb_cfg.require_close_above_prior_high = True
    if bool(getattr(args, "bb_require_middle_slope_positive", False)):
        bb_cfg.require_bb_middle_slope_positive = True
    if bool(getattr(args, "bb_require_price_above_vwap", False)):
        bb_cfg.require_price_above_vwap = True
    if bool(getattr(args, "bb_enable_trailing_atr", False)):
        bb_cfg.enable_trailing_atr = True
    if args.bb_trailing_atr_multiple is not None:
        bb_cfg.trailing_atr_multiple = float(args.bb_trailing_atr_multiple)
    if args.bb_trail_after_atr_multiple is not None:
        bb_cfg.trail_after_atr_multiple = float(args.bb_trail_after_atr_multiple)

    donchian_cfg = config.INTRADAY.donchian_breakout
    if getattr(args, "donchian_lookback_bars", None) is not None:
        donchian_cfg.lookback_bars = int(args.donchian_lookback_bars)
    if getattr(args, "donchian_use_close_channel", None) is not None:
        donchian_cfg.use_close_channel = parse_bool_cli_arg(args.donchian_use_close_channel)
    if getattr(args, "donchian_volume_multiple", None) is not None:
        donchian_cfg.volume_multiple = float(args.donchian_volume_multiple)
    if getattr(args, "donchian_atr_expansion_min", None) is not None:
        donchian_cfg.atr_expansion_min = float(args.donchian_atr_expansion_min)
    if getattr(args, "donchian_atr_expansion_max", None) is not None:
        donchian_cfg.atr_expansion_max = float(args.donchian_atr_expansion_max)
    if getattr(args, "donchian_confirmation_mode", None) is not None:
        donchian_cfg.confirmation_mode = str(args.donchian_confirmation_mode).strip().lower()
    if getattr(args, "donchian_stop_mode", None) is not None:
        donchian_cfg.stop_mode = str(args.donchian_stop_mode).strip().lower()
    if getattr(args, "donchian_atr_stop_multiple", None) is not None:
        donchian_cfg.atr_stop_multiple = float(args.donchian_atr_stop_multiple)
    if getattr(args, "donchian_exit_mode", None) is not None:
        donchian_cfg.exit_mode = str(args.donchian_exit_mode).strip().lower()
    if getattr(args, "donchian_atr_tp_multiple", None) is not None:
        donchian_cfg.atr_tp_multiple = float(args.donchian_atr_tp_multiple)
    if getattr(args, "donchian_enable_trailing_atr", None) is not None:
        donchian_cfg.enable_trailing_atr = parse_bool_cli_arg(args.donchian_enable_trailing_atr)
    if getattr(args, "donchian_trailing_atr_multiple", None) is not None:
        donchian_cfg.trailing_atr_multiple = float(args.donchian_trailing_atr_multiple)
    if getattr(args, "donchian_max_hold_bars", None) is not None:
        donchian_cfg.max_hold_bars = int(args.donchian_max_hold_bars)
    if getattr(args, "donchian_cooldown_bars", None) is not None:
        donchian_cfg.cooldown_bars_after_stop = int(args.donchian_cooldown_bars)

    enabled = parse_enabled_strategies_arg(args.enabled_strategies)
    if enabled is not None:
        config.INTRADAY.enabled_strategies = tuple(enabled)


def _utc_datetime_index(idx: Any) -> pd.DatetimeIndex:
    """Coerce a bar index to UTC-aware timestamps (Alpaca historical bars are often tz-naive)."""
    if isinstance(idx, pd.Timestamp):
        ts = idx
        if ts.tz is None:
            ts = ts.tz_localize(timezone.utc)
        else:
            ts = ts.tz_convert(timezone.utc)
        return pd.DatetimeIndex([ts])
    di = pd.DatetimeIndex(idx)
    if di.tz is None:
        return di.tz_localize(timezone.utc)
    return di.tz_convert(timezone.utc)


def _journal_side(signal: Any) -> str:
    raw = getattr(signal, "direction", "")
    d = str(getattr(raw, "value", raw) if raw is not None else "").upper()
    return "short" if d == "SHORT" else "long"


def setup_logging() -> None:
    os.makedirs(LOG_DIR, exist_ok=True)
    formatter = logging.Formatter(LOG_FORMAT, datefmt=LOG_DATEFMT)
    root = logging.getLogger()
    root.setLevel(logging.INFO)
    root.handlers = []

    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(formatter)
    root.addHandler(sh)

    log_path = os.path.join(LOG_DIR, f"bot_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log")
    fh = logging.FileHandler(log_path, encoding="utf-8")
    fh.setFormatter(formatter)
    root.addHandler(fh)

    assessment_logger.setLevel(logging.INFO)
    assessment_logger.propagate = True


class TradingSystem:
    def __init__(self, *, dry_run: bool = False, dashboard: bool = False) -> None:
        self.dry_run = dry_run
        self.dashboard = dashboard
        self.notifier = Notifier()
        self.trade_logger = TradeLogger()
        self.monitoring_logger = MonitoringLogger(log_dir=os.path.join(os.path.dirname(__file__), "data", "logs"))
        self.event_notifier = EventNotifier(monitoring_logger=self.monitoring_logger)
        self.alpaca = AlpacaClient(paper_trading=(config.MODE == "paper"), max_retries=3)
        self.market_data = MarketDataClient()
        self.risk_manager = RiskManager(notifier=self.notifier)
        self.order_executor = BrokerOrderExecutor(alpaca_client=self.alpaca)
        self.position_manager = BrokerPositionManager(
            alpaca_client=self.alpaca,
            circuit_breaker=self.risk_manager.circuit_breaker,
            notifier=self.notifier,
            trade_logger=self.trade_logger,
            order_executor=self.order_executor,
            monitoring_logger=self.monitoring_logger,
        )

        self.hmm: Optional[VolatilityHmmEngine] = None
        self.strategy: Optional[Any] = None
        self.current_regime_state: Optional[Any] = None
        self.running = False
        self.pause_signals = False
        self.last_bar_received_at = datetime.now(timezone.utc)
        self.last_retrain_at: Optional[datetime] = None
        self._persisted_peak_equity: float = 0.0
        self._hmm_daily_bars: pd.DataFrame = pd.DataFrame()
        self._hmm_last_closed_bar_ts: Optional[pd.Timestamp] = None
        self._hmm_closed_bars_since_retrain: int = 0
        self._last_halt_flatten_key: Optional[str] = None
        self._hmm_consecutive_failures: int = 0
        self.bar_events: "Queue[Any]" = Queue()
        self.quote_cache: Dict[str, Any] = {}
        self.bar_history: Dict[str, pd.DataFrame] = {}
        self.recent_signals: List[Dict[str, Any]] = []
        self.api_latency_ms: float = 0.0
        self._load_recent_history()

    def startup(self) -> None:
        logger.info("1) Loading config, connecting to Alpaca, verifying account")
        account = self.alpaca.get_account()
        logger.info(
            "Account verified: status=%s equity=%s buying_power=%s",
            account.status,
            account.equity,
            account.buying_power,
        )
        self.monitoring_logger.log_main(
            "account_verified",
            self._monitoring_context(),
            event_payload={"status": str(account.status)},
        )

        logger.info("2) Checking market hours")
        if getattr(config, "USE_EQUITY_SESSION_CLOCK", True):
            if not self.alpaca.is_market_open():
                logger.warning("Market out of hours: no new entries until open")
                self.event_notifier.notify_api_lost("Market currently out of hours", self._monitoring_context())
        else:
            logger.info("Crypto mode (24/7): skipping US equity session gate for entries")

        logger.info("3) Loading persisted state snapshot")
        self._load_state_snapshot()

        logger.info("4) Loading/training HMM")
        self._load_or_train_hmm()

        logger.info("5) Initializing risk manager with Alpaca portfolio")
        _ = self._build_portfolio_state()

        logger.info("6) Initializing position tracker and syncing positions")
        self.position_manager.sync_on_startup()

        logger.info("7) Starting websocket market feeds")
        self._start_feeds()

        logger.info("8) System state summary")
        self._print_system_state()
        self._write_dashboard_state()
        logger.info("System Online")

    def run(self) -> None:
        self.running = True
        logger.info("Main loop running; waiting for websocket bars (Alpaca crypto stream uses 1-minute bars)")
        while self.running:
            try:
                bar = self.bar_events.get(timeout=1.0)
                self.last_bar_received_at = datetime.now(timezone.utc)
                self._on_new_bar(bar)
                self._check_feed_health()
                self._maybe_weekly_retrain()
                self._heartbeat_soft_exits()
                self._heartbeat_regime_poll()
            except Empty:
                self._check_feed_health()
                self._heartbeat_soft_exits()
                self._heartbeat_regime_poll()
                now = datetime.now(timezone.utc)
                nxt = getattr(self, "_idle_log_after", None)
                if nxt is None or now >= nxt:
                    self._idle_log_after = now + timedelta(seconds=120)
                    th = getattr(self.market_data, "_stream_thread", None)
                    alive = bool(th and th.is_alive())
                    logger.info("Queue idle (no bar this poll); market_data_stream_thread_alive=%s", alive)
            except Exception as exc:
                logger.error("Unhandled runtime error: %s", exc)
                logger.error(traceback.format_exc())
                self._save_state_snapshot()
                self.monitoring_logger.log_alert(
                    "unhandled_runtime_exception",
                    self._monitoring_context(),
                    event_payload={"error": str(exc)},
                )
                brief = f"{type(exc).__name__}: {exc!s}"
                if len(brief) > 1800:
                    brief = brief[:1800] + "…"
                self.notifier.notify_kill_switch(
                    f"Unhandled runtime exception — {brief}",
                    self.trade_logger.get_daily_pnl(),
                )

    def shutdown(self, reason: str) -> None:
        logger.info("Shutdown initiated: %s", reason)
        self.running = False
        self.market_data.stop_stream()
        self.position_manager.stop_trade_updates()
        self._save_state_snapshot()
        self._print_session_summary()
        self.notifier.notify_bot_stopped(reason)

    def _start_feeds(self) -> None:
        from alpaca.data.timeframe import TimeFrame, TimeFrameUnit

        tf = TimeFrame(5, TimeFrameUnit.Minute)
        self.market_data.subscribe_bars(config.WATCHLIST, tf, self._enqueue_bar)
        self.market_data.subscribe_quotes(config.WATCHLIST, self._on_quote)
        self.position_manager.start_trade_updates()

    def _enqueue_bar(self, bar: Any) -> None:
        if not getattr(self, "_logged_first_ws_bar", False):
            self._logged_first_ws_bar = True
            logger.info("First websocket bar received symbol=%s", getattr(bar, "symbol", ""))
        self.bar_events.put(bar)

    def _on_quote(self, quote: Any) -> None:
        self.quote_cache[str(quote.symbol)] = quote

    def _on_new_bar(self, bar: Any) -> None:
        symbol = str(bar.symbol)
        self._append_bar(symbol, bar)
        if self.pause_signals:
            logger.warning("Signals paused due to data feed condition; stops remain active")
            self.monitoring_logger.log_alert("signals_paused_feed_drop", self._monitoring_context())
            return

        prev_regime = str(getattr(self.current_regime_state, "label", "unknown"))
        self._merge_hmm_daily_tail_from_5m_if_applicable(symbol)
        self._maybe_step_hmm_regime_daily_for_symbol(symbol)
        regime_state = self.current_regime_state
        if regime_state is None:
            return
        new_regime = str(getattr(regime_state, "label", "unknown"))
        if new_regime != prev_regime and prev_regime != "unknown":
            self.event_notifier.notify_regime_change(prev_regime, new_regime, self._monitoring_context())

        bars_map = {sym: df for sym, df in self.bar_history.items() if len(df) >= 250}
        if not bars_map:
            return
        signals = self._generate_live_signals(bars_map, regime_state)

        state = self._build_portfolio_state()
        for sig in signals:
            decision = self.risk_manager.validate_signal(sig, state)
            if not decision.approved:
                assessment_logger.info("symbol=%s decision=REJECT reason=%s", sig.symbol, decision.rejection_reason)
                self.monitoring_logger.log_trade(
                    "signal_rejected",
                    self._monitoring_context(),
                    event_payload={"symbol": sig.symbol, "reason": decision.rejection_reason},
                )
                continue

            approved_signal = decision.modified_signal
            if decision.modifications:
                assessment_logger.info(
                    "symbol=%s decision=MODIFIED mods=%s",
                    sig.symbol,
                    "|".join(decision.modifications),
                )
                self.monitoring_logger.log_trade(
                    "signal_modified",
                    self._monitoring_context(),
                    event_payload={"symbol": sig.symbol, "mods": decision.modifications},
                )
            if self.dry_run:
                assessment_logger.info("symbol=%s decision=DRY_RUN_APPROVED", sig.symbol)
                continue
            result = self.order_executor.submit_order(approved_signal, retry_market=True)
            self.recent_signals.insert(
                0,
                {
                    "time": datetime.now(timezone.utc).strftime("%H:%M"),
                    "timestamp": datetime.now(timezone.utc),
                    "symbol": str(approved_signal.symbol),
                    "direction": str(getattr(approved_signal.direction, "value", approved_signal.direction)),
                    "action": f"{result.status}",
                    "regime": getattr(regime_state, "label", "unknown"),
                },
            )
            self.recent_signals = self.recent_signals[:20]
            assessment_logger.info(
                "symbol=%s order_status=%s trade_id=%s reason=%s",
                sig.symbol,
                result.status,
                result.trade_id,
                result.reason or "",
            )
            self.monitoring_logger.log_trade(
                "order_submitted",
                self._monitoring_context(),
                event_payload={"symbol": sig.symbol, "status": result.status, "trade_id": result.trade_id},
            )
            if not self.dry_run and result.status == "filled":
                self.position_manager.reconcile_from_broker(log=False)
            if result.status == "filled" and float(getattr(result, "filled_qty", 0.0) or 0.0) > 0.0:
                ap = approved_signal
                entry_px = float(result.fill_price or getattr(ap, "entry_price", 0.0) or 0.0)
                stop_px = float(getattr(ap, "stop_loss", 0.0) or 0.0)
                tp_raw = getattr(ap, "take_profit", None)
                target_px = float(tp_raw) if tp_raw not in (None, "", 0, 0.0) else entry_px
                side = _journal_side(ap)
                try:
                    self.trade_logger.log_entry(
                        symbol=str(ap.symbol),
                        entry_price=entry_px,
                        qty=float(result.filled_qty),
                        side=side,
                        stop=stop_px,
                        target=target_px,
                        trigger_signals=str(getattr(ap, "strategy_name", "") or ""),
                        sentiment_score=float(getattr(ap, "confidence", 0.0) or 0.0),
                        order_id=str(getattr(result, "order_id", "") or "") or None,
                        trade_id=str(getattr(result, "trade_id", "") or "") or None,
                        asset_market=str(getattr(config, "ASSET_MARKET", "equities") or "equities"),
                    )
                except Exception as exc:
                    logger.warning("trade_journal_entry_failed symbol=%s err=%s", ap.symbol, exc)
                slots_left = max(0, int(config.RISK.max_daily_trades) - len(self.trade_logger.get_trades_today()))
                try:
                    self.notifier.notify_entry(
                        symbol=str(ap.symbol),
                        side=side,
                        entry=entry_px,
                        stop=stop_px,
                        target=target_px,
                        entries_remaining_today=slots_left,
                    )
                except Exception as exc:
                    logger.warning("discord_entry_notify_failed symbol=%s err=%s", ap.symbol, exc)

        self._update_trailing_stops(regime_state)
        self._run_circuit_breaker_check(regime_state)
        day_pnl = self.trade_logger.get_daily_pnl()
        if abs(day_pnl) >= float(config.CAPITAL_USD) * 0.02:
            self.event_notifier.notify_large_pnl(day_pnl, float(config.CAPITAL_USD) * 0.02, self._monitoring_context())
        self._write_dashboard_state()
        if self.dashboard:
            self._refresh_dashboard(regime_state, signals)

    def _hmm_symbol(self) -> str:
        return str(getattr(config.HMM, "training_symbol", "SPY") or "SPY").upper()

    def _refresh_hmm_daily_history_from_market(self) -> None:
        from alpaca.data.timeframe import TimeFrame

        sym = self._hmm_symbol()
        end = datetime.now(timezone.utc)
        start = end - timedelta(days=1600)
        try:
            bars = self.market_data.get_historical_bars(symbol=sym, timeframe=TimeFrame.Day, start=start, end=end)
            self._hmm_daily_bars = bars.copy() if bars is not None and not bars.empty else pd.DataFrame()
            if not self._hmm_daily_bars.empty and self._hmm_daily_bars.index.tz is None:
                self._hmm_daily_bars.index = self._hmm_daily_bars.index.tz_localize(timezone.utc)
        except Exception as exc:
            logger.warning("HMM daily history fetch failed: %s", exc)
            self._hmm_daily_bars = pd.DataFrame()

    def _merge_hmm_daily_tail_from_5m_if_applicable(self, symbol: str) -> None:
        if symbol.upper() != self._hmm_symbol():
            return
        intraday = self.bar_history.get(symbol)
        if intraday is None or intraday.empty or self._hmm_daily_bars is None or self._hmm_daily_bars.empty:
            return
        idx = intraday.index
        utc_idx = _utc_datetime_index(idx)
        day_anchor = utc_idx[-1].normalize()
        norm_idx = utc_idx.normalize()
        same = intraday.loc[norm_idx == day_anchor]
        if same.empty:
            return
        o = float(same["open"].iloc[0])
        h = float(same["high"].astype(float).max())
        low = float(same["low"].astype(float).min())
        c = float(same["close"].iloc[-1])
        v = float(same["volume"].astype(float).sum())
        tail_ts = _utc_datetime_index(same.index[-1]).normalize()[0]
        partial = pd.DataFrame([[o, h, low, c, v]], columns=["open", "high", "low", "close", "volume"], index=[tail_ts])
        hist = self._hmm_daily_bars.copy()
        if hist.index.tz is None:
            hist.index = hist.index.tz_localize(timezone.utc)
        hist = hist[hist.index.normalize() != tail_ts]
        self._hmm_daily_bars = pd.concat([hist, partial]).sort_index()

    def _clean_daily_hmm_features(self) -> Optional[pd.DataFrame]:
        if self._hmm_daily_bars is None or self._hmm_daily_bars.empty:
            return None
        z, lr = build_hmm_feature_matrix(
            self._hmm_daily_bars,
            zscore_window=config.HMM.feature_zscore_window,
        )
        clean_z, _ = dropna_features_and_return(z, lr)
        return clean_z if not clean_z.empty else None

    def _next_closed_daily_feature_row(self) -> Optional[Tuple[np.ndarray, pd.Timestamp]]:
        clean_z = self._clean_daily_hmm_features()
        if clean_z is None or len(clean_z) < 1:
            return None
        now_norm = pd.Timestamp(datetime.now(timezone.utc)).normalize()
        last_idx = clean_z.index[-1]
        last_ts = pd.Timestamp(last_idx)
        if last_ts.tzinfo is None:
            last_ts = last_ts.tz_localize(timezone.utc)
        else:
            last_ts = last_ts.tz_convert(timezone.utc)
        last_norm = last_ts.normalize()
        if last_norm < now_norm or len(clean_z) == 1:
            ts = pd.Timestamp(clean_z.index[-1])
            row = clean_z.iloc[-1].to_numpy(dtype=float)
        else:
            if len(clean_z) < 2:
                return None
            ts = pd.Timestamp(clean_z.index[-2])
            row = clean_z.iloc[-2].to_numpy(dtype=float)
        if ts.tzinfo is None:
            ts = ts.tz_localize(timezone.utc)
        else:
            ts = ts.tz_convert(timezone.utc)
        if self._hmm_last_closed_bar_ts is not None:
            prev = pd.Timestamp(self._hmm_last_closed_bar_ts)
            if prev.tzinfo is None:
                prev = prev.tz_localize(timezone.utc)
            else:
                prev = prev.tz_convert(timezone.utc)
            if ts <= prev:
                return None
        return row, ts

    def _maybe_step_hmm_regime_daily_for_symbol(self, symbol: str) -> bool:
        if self.hmm is None or symbol.upper() != self._hmm_symbol():
            return False
        tup = self._next_closed_daily_feature_row()
        if tup is None:
            return False
        x, ts = tup
        if not np.all(np.isfinite(x)):
            self._register_hmm_inference_skip("non_finite_daily_features")
            return False
        try:
            regime = self.hmm.update_online(x)
            self.current_regime_state = regime
            self._hmm_last_closed_bar_ts = ts
            self._hmm_closed_bars_since_retrain += 1
            self._hmm_consecutive_failures = 0
            return True
        except Exception as exc:
            self._register_hmm_inference_skip(str(exc))
            logger.error("HMM update_online failed: %s", exc)
            return False

    def _register_hmm_inference_skip(self, reason: str) -> None:
        self._hmm_consecutive_failures += 1
        try:
            ctx = self._monitoring_context()
        except Exception:
            ctx = MonitoringContext(regime="unknown", probability=0.0, equity=0.0, positions=0, daily_pnl=0.0)
        self.monitoring_logger.log_alert(
            "hmm_error_skip_signals",
            ctx,
            event_payload={"reason": reason, "consecutive": self._hmm_consecutive_failures},
        )
        if self._hmm_consecutive_failures >= 3:
            self.pause_signals = True
            logger.warning("HMM: pausing new signals after repeated inference failures")

    def _prime_hmm_online_from_daily_history(self) -> None:
        if self.hmm is None:
            return
        clean_z = self._clean_daily_hmm_features()
        if clean_z is None or clean_z.empty:
            return
        now_norm = pd.Timestamp(datetime.now(timezone.utc)).normalize()
        last_ts = pd.Timestamp(clean_z.index[-1])
        if last_ts.tzinfo is None:
            last_ts = last_ts.tz_localize(timezone.utc)
        else:
            last_ts = last_ts.tz_convert(timezone.utc)
        if last_ts.normalize() >= now_norm and len(clean_z) >= 2:
            closed = clean_z.iloc[:-1]
        else:
            closed = clean_z
        rs = None
        for i in range(len(closed)):
            row = closed.iloc[i].to_numpy(dtype=float)
            if not np.all(np.isfinite(row)):
                continue
            rs = self.hmm.update_online(row)
        if rs is not None:
            self.current_regime_state = rs
        if len(closed):
            self._hmm_last_closed_bar_ts = pd.Timestamp(closed.index[-1])
        self._hmm_consecutive_failures = 0

    def _halt_latch_key(self, status: Any) -> str:
        parts: List[str] = []
        if getattr(status, "daily_halt_active", False):
            parts.append("daily_halt")
        if getattr(status, "weekly_halt_active", False):
            parts.append("weekly_halt")
        if getattr(status, "peak_halt_active", False):
            parts.append("peak_halt")
        return "|".join(sorted(parts)) if parts else ""

    def _compute_features(self, symbol: str) -> Optional[pd.DataFrame]:
        """Standardized HMM features from **daily** bars (same timeframe as training). ``symbol`` ignored.

        When ``config.REGIME_DAILY_CLOSES_UTC`` (crypto), daily bars follow **UTC** calendar
        boundaries per Alpaca crypto dailies — not US RTH session days.
        """
        _ = symbol
        return self._clean_daily_hmm_features()

    def _predict_regime(self, features: pd.DataFrame) -> Optional[Any]:
        """Forward one row; returns ``None`` on failure (no stale regime). Tests / tools only."""
        if self.hmm is None:
            return None
        try:
            x_last = features.to_numpy(dtype=float)[-1]
            if not np.all(np.isfinite(x_last)):
                self._register_hmm_inference_skip("non_finite_features")
                return None
            regime = self.hmm.update_online(x_last)
            self.current_regime_state = regime
            self._hmm_consecutive_failures = 0
            return regime
        except Exception as exc:
            logger.error("HMM error: %s", exc)
            self._register_hmm_inference_skip(str(exc))
            return None

    def _run_circuit_breaker_check(self, regime_state: Any) -> None:
        state = self._build_portfolio_state()
        status = self.risk_manager.circuit_breaker.check(state, hmm_regime=getattr(regime_state, "label", "unknown"))
        if not status.halt_active:
            self._last_halt_flatten_key = None
            return
        if self.dry_run:
            return
        key = self._halt_latch_key(status)
        if not key:
            return
        if self._last_halt_flatten_key == key:
            return
        self._last_halt_flatten_key = key
        logger.warning("Circuit breaker halt active; flattening positions (tier=%s)", key)
        self.event_notifier.notify_circuit_breaker("halt_active", state.drawdown, self._monitoring_context())
        self.order_executor.close_all_positions()

    def _init_strategy_orchestrator(self) -> None:
        if getattr(config.INTRADAY, "use_intraday_orchestrator", False):
            self.strategy = IntradayOrchestrator(
                use_hmm_overlay=True,
                strategy_filter=str(getattr(config.INTRADAY, "default_strategy_mode", "orchestrated")),
            )
        elif self.hmm is not None:
            self.strategy = StrategyOrchestrator(list(self.hmm._regime_infos))

    def _generate_live_signals(self, bars_map: Dict[str, pd.DataFrame], regime_state: Any) -> List[Any]:
        orch = self.strategy
        if orch is None and self.hmm is not None:
            self._init_strategy_orchestrator()
            orch = self.strategy
        if orch is None:
            return []
        if isinstance(orch, IntradayOrchestrator):
            state = self._build_portfolio_state()
            out: List[Any] = []
            for sym, df in bars_map.items():
                sigs = orch.generate_signals(
                    sym,
                    df,
                    regime_state=regime_state,
                    bar_timestamp=df.index[-1] if len(df) else None,
                    portfolio_equity=float(state.equity),
                )
                out.extend(sigs)
            return out
        return orch.generate_signals(
            symbols=list(bars_map.keys()),
            bars=bars_map,
            regime_state=regime_state,
            is_flickering=bool(regime_state.flickering),
            current_allocations_pct=self._current_allocations_pct(),
        )

    def _record_orchestrator_stop_out(self, sym: str) -> None:
        """Update strategy orchestrator stop-out cooldown after a soft stop fill."""
        orch = self.strategy
        if orch is None:
            return
        bh = self.bar_history.get(sym)
        if bh is not None and len(bh.index):
            last_ts = bh.index[-1]
            orch.record_stop_out(sym, bar_time=pd.Timestamp(last_ts).to_pydatetime())
        else:
            orch.record_stop_out(sym)

    def _update_trailing_stops(self, regime_state: Any) -> None:
        if self.dry_run:
            return
        orch = self.strategy
        if orch is None and self.hmm is not None:
            self._init_strategy_orchestrator()
            orch = self.strategy
        rid = int(getattr(regime_state, "state_id", 0))
        if orch is not None and hasattr(orch, "vol_position_score"):
            score = float(orch.vol_position_score(rid))
        else:
            score = 0.5
        ex = config.EXECUTION
        if score <= 1.0 / 3.0:
            mult = float(ex.atr_mult_low_vol_bucket)
        elif score >= 2.0 / 3.0:
            mult = float(ex.atr_mult_high_vol_bucket)
        else:
            mult = float(ex.atr_mult_mid_vol_bucket)

        atr_win = int(config.STRATEGY.indicators.atr_window)
        for sym, pos in self.position_manager.positions.items():
            bars = self.bar_history.get(sym)
            if bars is None or len(bars) < max(20, atr_win + 1):
                continue
            atr = AverageTrueRange(
                high=bars["high"].astype(float),
                low=bars["low"].astype(float),
                close=bars["close"].astype(float),
                window=atr_win,
            ).average_true_range().iloc[-1]
            if pd.isna(atr):
                continue
            atr_f = float(atr)
            px = float(pos.current_price)
            if pos.side == "short":
                new_stop = px + atr_f * mult
            else:
                new_stop = px - atr_f * mult
            self.order_executor.modify_stop(sym, new_stop)

        # Evaluate fractional soft stops against the latest mark prices. The
        # executor closes any position whose stop is breached.
        last_prices = {
            sym: float(pos.current_price)
            for sym, pos in self.position_manager.positions.items()
            if float(getattr(pos, "current_price", 0.0) or 0.0) > 0
        }
        triggered = self.order_executor.evaluate_soft_stops(last_prices)
        for sym, outcome in triggered.items():
            if outcome in ("closed", "closed_stop", "closed_tp"):
                self.monitoring_logger.log_alert(
                    "soft_stop_triggered",
                    self._monitoring_context(),
                    event_payload={"symbol": sym, "price": last_prices.get(sym), "outcome": outcome},
                )
            if outcome == "closed_stop":
                self._record_orchestrator_stop_out(sym)

    def _build_portfolio_state(self) -> PortfolioState:
        t0 = time.perf_counter()
        account = self.alpaca.get_account()
        self.api_latency_ms = max((time.perf_counter() - t0) * 1000.0, 0.0)
        positions = [
            PositionState(
                symbol=p.symbol,
                market_value=abs(p.current_price * p.qty),
                side=p.side,
            )
            for p in self.position_manager.positions.values()
        ]
        eq = float(account.equity)
        self._persisted_peak_equity = max(float(self._persisted_peak_equity), eq)
        peak = float(self._persisted_peak_equity)
        flick_n = int(self.hmm.get_regime_flicker_change_count()) if self.hmm else 0
        flick_w = max(int(config.HMM.flicker_window), 1)
        flick_norm = float(flick_n) / float(flick_w)
        return PortfolioState(
            equity=eq,
            cash=float(account.cash),
            buying_power=float(account.buying_power),
            positions=positions,
            daily_pnl=self.trade_logger.get_daily_pnl(),
            weekly_pnl=self.trade_logger.get_weekly_pnl(),
            peak_equity=peak,
            drawdown=max((peak - eq) / max(peak, 1e-9), 0.0),
            circuit_breaker_status=self.risk_manager.circuit_breaker.status,
            flicker_change_count=flick_n,
            flicker_rate=flick_norm,
            daily_trades_count=len(self.trade_logger.get_trades_today()),
            recent_signals=list(self.recent_signals),
        )

    def _current_allocations_pct(self) -> Dict[str, float]:
        state = self._build_portfolio_state()
        eq = max(state.equity, 1e-9)
        return {p.symbol: float(p.market_value) / eq for p in state.positions}

    def _heartbeat_soft_exits(self) -> None:
        """Evaluate soft stops/TPs even when bars are quiet.

        Crypto / fractional positions rely on bot-side soft stops + take-profits.
        Before this heartbeat, they only fired inside ``_on_new_bar`` — so a
        websocket feed drop or any quiet period left those positions unprotected.
        Polls at most every ``HEARTBEAT_SOFT_EXIT_SECONDS`` (default 30s) using
        the latest cached quote per symbol (or, if no quote is cached, the most
        recent close from ``bar_history``). Cheap enough to run every loop iter.
        """
        now = datetime.now(timezone.utc)
        nxt = getattr(self, "_heartbeat_soft_exits_after", None)
        if nxt is not None and now < nxt:
            return
        self._heartbeat_soft_exits_after = now + timedelta(seconds=HEARTBEAT_SOFT_EXIT_SECONDS)
        soft_stops = getattr(self.order_executor, "soft_stops", {}) or {}
        if not soft_stops:
            return
        last_prices: Dict[str, float] = {}
        for sym in soft_stops.keys():
            q = self.quote_cache.get(sym)
            px = None
            if q is not None:
                bid = getattr(q, "bid_price", None) or getattr(q, "bid", None)
                ask = getattr(q, "ask_price", None) or getattr(q, "ask", None)
                if bid and ask:
                    try:
                        px = (float(bid) + float(ask)) / 2.0
                    except (TypeError, ValueError):
                        px = None
            if px is None:
                df = self.bar_history.get(sym)
                if df is not None and not df.empty:
                    try:
                        px = float(df["close"].iloc[-1])
                    except Exception:
                        px = None
            if px is not None and px > 0:
                last_prices[sym] = float(px)
        if not last_prices:
            return
        triggered = self.order_executor.evaluate_soft_stops(last_prices)
        for sym, outcome in triggered.items():
            if outcome in {"closed_stop", "closed_tp", "closed"}:
                self.monitoring_logger.log_alert(
                    "soft_exit_heartbeat",
                    self._monitoring_context(),
                    event_payload={
                        "symbol": sym,
                        "outcome": outcome,
                        "price": last_prices.get(sym),
                    },
                )
                try:
                    self.position_manager.reconcile_from_broker(log=False)
                except Exception as exc:
                    logger.warning("heartbeat reconcile failed err=%s", exc)
            if outcome == "closed_stop":
                self._record_orchestrator_stop_out(sym)

    def _heartbeat_regime_poll(self) -> None:
        """Refresh the HMM training-symbol daily history when the watchlist
        doesn't include the regime symbol.

        Without this fallback, multi-symbol equity setups where SPY (the regime
        proxy) is not subscribed to live bars would never advance the regime,
        because `_maybe_step_hmm_regime_daily_for_symbol` only runs when the
        incoming bar's symbol matches the HMM training symbol. Polls at most
        every ``HEARTBEAT_REGIME_POLL_SECONDS`` (default 600s).
        """
        if self.hmm is None:
            return
        now = datetime.now(timezone.utc)
        nxt = getattr(self, "_heartbeat_regime_poll_after", None)
        if nxt is not None and now < nxt:
            return
        self._heartbeat_regime_poll_after = now + timedelta(seconds=HEARTBEAT_REGIME_POLL_SECONDS)
        sym = self._hmm_symbol()
        if sym in [s.upper() for s in (config.WATCHLIST or [])]:
            return  # regime symbol is already subscribed via WS
        try:
            self._refresh_hmm_daily_history_from_market()
            self._maybe_step_hmm_regime_daily_for_symbol(sym)
        except Exception as exc:
            logger.warning("regime poll failed symbol=%s err=%s", sym, exc)

    def _check_feed_health(self) -> None:
        age = datetime.now(timezone.utc) - self.last_bar_received_at
        if age > timedelta(minutes=15):
            self.pause_signals = True
            logger.warning("Data feed drop detected (>%s). Pausing signals; stops remain active.", age)
            self.event_notifier.notify_data_feed_down(f"No bars for {age}", self._monitoring_context())
        elif self.pause_signals and age < timedelta(minutes=2):
            self.pause_signals = False
            logger.info("Data feed recovered; resuming signal evaluation")

    def _maybe_weekly_retrain(self) -> None:
        now = datetime.now(timezone.utc)
        wall_due = self.last_retrain_at is None or (now - self.last_retrain_at) >= timedelta(days=7)
        bar_due = VolatilityHmmEngine.retrain_due(self._hmm_closed_bars_since_retrain)
        if not wall_due and not bar_due:
            return
        logger.info("HMM retrain trigger wall_clock_due=%s bar_due=%s", wall_due, bar_due)
        self.monitoring_logger.log_main(
            "hmm_retrain_scheduled",
            self._monitoring_context(),
            event_payload={"wall_due": wall_due, "bar_due": bar_due, "bars_since": self._hmm_closed_bars_since_retrain},
        )
        self._load_or_train_hmm(force_retrain=True)

    def _load_or_train_hmm(self, force_retrain: bool = False) -> None:
        retrain = force_retrain
        if not os.path.exists(MODEL_PATH):
            retrain = True
        else:
            age = datetime.now(timezone.utc) - datetime.fromtimestamp(os.path.getmtime(MODEL_PATH), tz=timezone.utc)
            retrain = retrain or (age > timedelta(days=7))

        if not retrain:
            self.hmm = VolatilityHmmEngine.load(MODEL_PATH)
            self._init_strategy_orchestrator()
            self.last_retrain_at = datetime.fromtimestamp(os.path.getmtime(MODEL_PATH), tz=timezone.utc)
            td = self.hmm._training_meta.get("training_date")
            if td:
                try:
                    meta_dt = datetime.fromisoformat(str(td).replace("Z", "+00:00"))
                    if meta_dt.tzinfo is None:
                        meta_dt = meta_dt.replace(tzinfo=timezone.utc)
                    self.last_retrain_at = max(self.last_retrain_at, meta_dt)
                except ValueError:
                    pass
            logger.info("Loaded HMM model from %s (last_retrain_at=%s)", MODEL_PATH, self.last_retrain_at.isoformat())
            self._hmm_closed_bars_since_retrain = 0
            self._refresh_hmm_daily_history_from_market()
            if self._hmm_last_closed_bar_ts is None:
                self._prime_hmm_online_from_daily_history()
            else:
                self._maybe_step_hmm_regime_daily_for_symbol(self._hmm_symbol())
            if self.current_regime_state is None:
                logger.info("HMM regime unset after model load; priming from daily features")
                self._prime_hmm_online_from_daily_history()
            if self.current_regime_state is None:
                logger.warning(
                    "HMM has no current_regime_state after priming (daily history empty or unusable); "
                    "live strategy evaluation stays idle until regime is available",
                )
            return

        symbol = str(getattr(config.HMM, "training_symbol", "SPY") or "SPY").upper()
        logger.info("Training HMM on daily bars for macro proxy symbol=%s", symbol)
        end = datetime.now(timezone.utc)
        required_clean_rows = int(config.HMM.min_model_train_bars)
        feature_warmup_rows = int(config.HMM.feature_zscore_window)
        target_trading_rows = required_clean_rows + feature_warmup_rows + 20
        lookback_days = max(1300, int(target_trading_rows / 0.60))
        start = end - timedelta(days=lookback_days)
        from alpaca.data.timeframe import TimeFrame

        bars = self.market_data.get_historical_bars(symbol=symbol, timeframe=TimeFrame.Day, start=start, end=end)
        self._hmm_daily_bars = bars.copy() if bars is not None and not bars.empty else pd.DataFrame()
        z, lr = build_hmm_feature_matrix(bars, zscore_window=config.HMM.feature_zscore_window)
        clean_z, clean_lr = dropna_features_and_return(z, lr)
        if len(clean_z) < config.HMM.min_model_train_bars:
            raise RuntimeError(f"Not enough bars to train HMM ({len(clean_z)} rows)")
        self.hmm = VolatilityHmmEngine()
        self.hmm.fit(clean_z.to_numpy(dtype=float), clean_lr.to_numpy(dtype=float))
        self.hmm.save(MODEL_PATH)
        self._init_strategy_orchestrator()
        self.last_retrain_at = datetime.now(timezone.utc)
        self._hmm_closed_bars_since_retrain = 0
        self._hmm_last_closed_bar_ts = None
        self._prime_hmm_online_from_daily_history()
        logger.info("Trained and saved HMM model")
        self.event_notifier.notify_hmm_retrained(MODEL_PATH, self._monitoring_context())

    def _load_recent_history(self) -> None:
        from alpaca.data.timeframe import TimeFrame, TimeFrameUnit

        end = datetime.now(timezone.utc)
        start = end - timedelta(days=240)
        tf = TimeFrame(5, TimeFrameUnit.Minute)
        for sym in config.WATCHLIST:
            try:
                bars = self.market_data.get_historical_bars(sym, tf, start, end)
                df = bars.tail(4000).copy()
                if not df.empty:
                    df.index = pd.to_datetime(df.index, utc=True)
                self.bar_history[sym] = df
            except Exception as exc:
                logger.warning("failed to preload bars symbol=%s err=%s", sym, exc)
                self.bar_history[sym] = pd.DataFrame(columns=["open", "high", "low", "close", "volume"])

    def _append_bar(self, symbol: str, bar: Any) -> None:
        df = self.bar_history.get(symbol)
        if df is None or df.empty:
            df = pd.DataFrame(columns=["open", "high", "low", "close", "volume"])
        ts = pd.to_datetime(getattr(bar, "timestamp", datetime.now(timezone.utc)), utc=True)
        df.loc[ts, ["open", "high", "low", "close", "volume"]] = [
            float(getattr(bar, "open", 0.0)),
            float(getattr(bar, "high", 0.0)),
            float(getattr(bar, "low", 0.0)),
            float(getattr(bar, "close", 0.0)),
            float(getattr(bar, "volume", 0.0)),
        ]
        self.bar_history[symbol] = df.sort_index().tail(5000)
        self.position_manager.update_position_mark(
            symbol,
            float(getattr(bar, "close", 0.0)),
            getattr(self.current_regime_state, "label", None),
        )

    def _save_state_snapshot(self) -> None:
        payload = {
            "saved_at": datetime.now(timezone.utc).isoformat(),
            "dry_run": self.dry_run,
            "pause_signals": self.pause_signals,
            "peak_equity": float(self._persisted_peak_equity),
            "hmm_last_closed_bar_ts": (
                self._hmm_last_closed_bar_ts.isoformat()
                if self._hmm_last_closed_bar_ts is not None
                else None
            ),
            "current_regime": asdict(self.current_regime_state) if self.current_regime_state is not None else None,
            "positions": {k: asdict(v) for k, v in self.position_manager.positions.items()},
            "circuit_breakers": self.risk_manager.circuit_breaker.get_history(),
            "soft_stops": dict(getattr(self.order_executor, "soft_stops", {}) or {}),
        }
        with open(STATE_SNAPSHOT_PATH, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, default=str)
        logger.info("State snapshot saved: %s", STATE_SNAPSHOT_PATH)

    def _load_state_snapshot(self) -> None:
        if not os.path.exists(STATE_SNAPSHOT_PATH):
            return
        try:
            with open(STATE_SNAPSHOT_PATH, "r", encoding="utf-8") as f:
                snap = json.load(f)
            pe = snap.get("peak_equity")
            if pe is not None:
                self._persisted_peak_equity = max(float(self._persisted_peak_equity), float(pe))
            soft_stops = snap.get("soft_stops") or {}
            if isinstance(soft_stops, dict) and soft_stops:
                self.order_executor.soft_stops.update(
                    {str(k): dict(v) for k, v in soft_stops.items() if isinstance(v, dict)}
                )
                logger.info("Recovered %d soft stops from snapshot", len(self.order_executor.soft_stops))
            hts = snap.get("hmm_last_closed_bar_ts")
            if hts:
                try:
                    self._hmm_last_closed_bar_ts = pd.Timestamp(hts)
                except Exception:
                    pass
            logger.info("Recovered state snapshot from %s (saved_at=%s)", STATE_SNAPSHOT_PATH, snap.get("saved_at"))
        except Exception as exc:
            logger.warning("Failed to load state snapshot: %s", exc)

    def _refresh_dashboard(self, regime_state: Any, signals: List[Any]) -> None:
        fc = int(self.hmm.get_regime_flicker_change_count()) if self.hmm else 0
        logger.info(
            "[Dashboard] regime=%s confidence=%.3f flicker_changes=%d positions=%d signals=%d",
            getattr(regime_state, "label", "unknown"),
            float(getattr(regime_state, "probability", 0.0)),
            fc,
            len(self.position_manager.positions),
            len(signals),
        )
        if fc > int(config.HMM.flicker_threshold):
            self.event_notifier.notify_flicker_exceeded(
                flicker_rate=float(fc),
                threshold=float(config.HMM.flicker_threshold),
                ctx=self._monitoring_context(),
            )

    def _monitoring_context(self) -> MonitoringContext:
        state = self._build_portfolio_state()
        return MonitoringContext(
            regime=str(getattr(self.current_regime_state, "label", "unknown")),
            probability=float(getattr(self.current_regime_state, "probability", 0.0)),
            equity=float(state.equity),
            positions=len(state.positions),
            daily_pnl=float(state.daily_pnl),
        )

    def _write_dashboard_state(self) -> None:
        st = self._build_portfolio_state()
        reg = self.current_regime_state
        daily_limit = float(config.RISK.daily_dd_halt)
        peak_limit = float(config.RISK.max_dd_from_peak)
        daily_dd = 0.0
        if st.equity > 0:
            daily_dd = max(-st.daily_pnl / st.equity, 0.0)
        alloc = sum(float(p.market_value) for p in st.positions) / max(st.equity, 1e-9)
        pos_rows = []
        for p in self.position_manager.positions.values():
            pnl_pct = 0.0
            if p.entry_price > 0:
                side_mult = 1.0 if p.side == "long" else -1.0
                pnl_pct = ((p.current_price - p.entry_price) / p.entry_price) * side_mult
            pos_rows.append(
                {
                    "symbol": p.symbol,
                    "side": p.side,
                    "price": p.current_price,
                    "pnl_pct": pnl_pct,
                    "stop": p.stop_level,
                    "holding": f"{int(p.holding_period_seconds // 3600)}h",
                }
            )
        fc = int(self.hmm.get_regime_flicker_change_count()) if self.hmm else 0
        fw = max(int(config.HMM.flicker_window), 1)
        hmm_trained = (
            self.last_retrain_at.strftime("%Y-%m-%d %H:%M UTC")
            if self.last_retrain_at is not None
            else "loaded"
        )
        meta_p = os.path.splitext(MODEL_PATH)[0] + ".meta.json"
        if os.path.isfile(meta_p):
            try:
                with open(meta_p, "r", encoding="utf-8") as mf:
                    meta = json.load(mf)
                if meta.get("training_date_utc"):
                    hmm_trained = str(meta.get("training_date_utc"))[:19] + "Z"
            except Exception:
                pass
        state = RichDashboardState(
            regime=str(getattr(reg, "label", "UNKNOWN")),
            probability=float(getattr(reg, "probability", 0.0)),
            stability_bars=int(getattr(reg, "consecutive_bars", 0)),
            flicker_change_count=fc,
            flicker_rate=float(fc) / float(fw),
            flicker_window=int(config.HMM.flicker_window),
            equity=float(st.equity),
            daily_pnl=float(st.daily_pnl),
            daily_pnl_pct=(float(st.daily_pnl) / max(float(st.equity), 1e-9)),
            allocation_pct=float(alloc),
            leverage=float(sum(float(p.market_value) for p in st.positions) / max(float(st.equity), 1e-9)),
            positions=pos_rows,
            recent_signals=list(self.recent_signals[:10]),
            daily_dd=float(daily_dd),
            daily_dd_limit=daily_limit,
            peak_dd=float(st.drawdown),
            peak_dd_limit=peak_limit,
            data_ok=not self.pause_signals,
            api_ok=True,
            api_latency_ms=float(self.api_latency_ms),
            hmm_last_trained=hmm_trained,
            mode=str(config.MODE).upper(),
        )
        write_dashboard_state(DASHBOARD_STATE_PATH, state)

    def _print_system_state(self) -> None:
        acct = self.alpaca.get_account()
        logger.info(
            "System state: mode=%s dry_run=%s watchlist=%d equity=%s buying_power=%s model=%s",
            config.MODE,
            self.dry_run,
            len(config.WATCHLIST),
            acct.equity,
            acct.buying_power,
            MODEL_PATH,
        )

    def _print_session_summary(self) -> None:
        # Trade-update websocket may not populate `positions` for all fills; REST is authoritative.
        self.position_manager.reconcile_from_broker()
        logger.info(
            "Session summary: trades_today=%d daily_pnl=%.2f weekly_pnl=%.2f open_positions=%d",
            len(self.trade_logger.get_trades_today()),
            self.trade_logger.get_daily_pnl(),
            self.trade_logger.get_weekly_pnl(),
            len(self.position_manager.positions),
        )


def _run_backtest_cli(argv: list[str]) -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Allocation walk-forward backtest. "
            "Precedence: CLI flag > environment variable > config.BACKTEST default. "
            "Asset class is controlled by ASSET_MARKET env var or --asset-market."
        )
    )
    parser.add_argument(
        "--symbols",
        required=True,
        help=(
            "Comma-separated symbols. Each symbol is backtested independently and the per-symbol "
            "results are saved under their own timestamped output directories."
        ),
    )
    parser.add_argument("--start", required=False, default="2019-01-01", help="YYYY-MM-DD")
    parser.add_argument("--end", required=False, default="2024-12-31", help="YYYY-MM-DD")
    parser.add_argument("--compare", action="store_true", help="Run benchmark comparisons")
    parser.add_argument("--stress-test", action="store_true", help="Run stress testing scenarios")
    parser.add_argument(
        "--asset-market",
        choices=["equities", "crypto"],
        default=None,
        help=(
            "Override ASSET_MARKET env var for this run; reapplies the crypto preset "
            "(BTC/USD symbol/training, wider stops, soft TIF) when set to crypto. "
            "Note: re-imports config to flip presets."
        ),
    )
    parser.add_argument(
        "--mode",
        choices=["research", "validation"],
        default=None,
        help=(
            "research = fast daily strategy-signal mode (signal_timeframe=1Day). "
            "validation = 5-minute live-parity mode (signal_timeframe=5Min). "
            "Default: config.BACKTEST.signal_timeframe."
        ),
    )
    parser.add_argument(
        "--signal-eval-interval-minutes",
        type=int,
        default=None,
        help="Validation-mode strategy cadence. Default = intraday_bar_minutes (live parity).",
    )
    parser.add_argument(
        "--validation-window-days",
        type=int,
        default=None,
        help="Trailing N-day window for validation runs (daily HMM warmup still uses full span).",
    )
    parser.add_argument("--no-cache", action="store_true", help="Disable OHLCV bar cache for this run.")
    parser.add_argument("--force-refresh-cache", action="store_true", help="Bypass cache reads and overwrite entries.")
    parser.add_argument("--cache-dir", default=None, help="Cache directory (defaults to config.BACKTEST.cache_dir).")
    parser.add_argument("--rebalance-threshold", type=float, default=None,
                        help="Override STRATEGY.rebalance.rebalance_threshold for this run.")
    parser.add_argument("--initial-capital", type=float, default=None,
                        help="Starting capital (default config.BACKTEST.initial_capital).")
    parser.add_argument("--train-window", type=int, default=None,
                        help="Walk-forward IS window size in daily bars.")
    parser.add_argument("--test-window", type=int, default=None,
                        help="Walk-forward OOS window size in daily bars.")
    parser.add_argument("--step-size", type=int, default=None,
                        help="Walk-forward step size between folds, in daily bars.")
    parser.add_argument("--commission-pct", type=float, default=None,
                        help="Per-trade commission percentage on notional (e.g. 0.002 = 0.20%). "
                             "Defaults to config.EXECUTION.crypto_commission_pct for crypto runs, 0 otherwise.")
    parser.add_argument("--no-simulate-exits", action="store_true",
                        help="Disable intra-bar stop/take-profit fill simulation (legacy allocation-only mode).")
    parser.add_argument("--tp-mode", choices=["off", "atr", "rr"], default=None,
                        help="Override EXECUTION.take_profit_mode (off / atr / rr).")
    parser.add_argument("--tp-rr-multiple", type=float, default=None,
                        help="Reward-to-risk multiple when --tp-mode=rr.")
    parser.add_argument(
        "--strategy",
        default=None,
        choices=["orchestrated", "vwap_mr", "ema_momentum", "bb_squeeze", "donchian_breakout", "all"],
        help="Intraday strategy mode (discrete engine). Default: orchestrated when crypto preset active.",
    )
    parser.add_argument(
        "--fast-regime-only",
        action="store_true",
        help="Backtest without HMM size/veto overlay.",
    )
    parser.add_argument(
        "--signal-timeframe",
        choices=["1m", "5m", "1Min", "5Min"],
        default=None,
        help="Intraday signal bar width for discrete backtest.",
    )
    parser.add_argument("--vwap-zscore-entry", type=float, default=None)
    parser.add_argument("--vwap-adx-max", type=float, default=None)
    parser.add_argument("--vwap-atr-stop-multiple", type=float, default=None)
    parser.add_argument("--vwap-atr-pause-multiple", type=float, default=None)
    parser.add_argument("--vwap-tp-mode", choices=["vwap", "half_vwap", "fixed_atr"], default=None)
    parser.add_argument("--vwap-fixed-tp-atr-multiple", type=float, default=None)
    parser.add_argument("--vwap-cooldown-bars", type=int, default=None)
    parser.add_argument("--ema-adx-min", type=float, default=None)
    parser.add_argument("--ema-volume-multiple", type=float, default=None)
    parser.add_argument("--ema-atr-stop-multiple", type=float, default=None)
    parser.add_argument("--ema-atr-tp-multiple", type=float, default=None)
    parser.add_argument("--ema-cooldown-bars", type=int, default=None)
    parser.add_argument(
        "--ema-allow-bear-bounce",
        choices=["true", "false"],
        default=None,
        help="Enable/disable bear-trend bounce entries for EMA momentum.",
    )
    parser.add_argument("--bb-period", type=int, default=None)
    parser.add_argument("--bb-stddev", type=float, default=None)
    parser.add_argument("--kc-period", type=int, default=None)
    parser.add_argument("--kc-atr-multiple", type=float, default=None)
    parser.add_argument("--bb-rsi-min", type=float, default=None)
    parser.add_argument("--bb-volume-multiple", type=float, default=None)
    parser.add_argument("--bb-min-atr-pct", type=float, default=None)
    parser.add_argument("--bb-atr-stop-multiple", type=float, default=None)
    parser.add_argument("--bb-atr-tp-multiple", type=float, default=None)
    parser.add_argument("--bb-cooldown-bars", type=int, default=None)
    parser.add_argument("--bb-max-hold-bars", type=int, default=None)
    parser.add_argument(
        "--bb-require-close-above-prior-high",
        nargs="?",
        const=True,
        default=False,
        type=parse_bool_cli_arg,
    )
    parser.add_argument(
        "--bb-require-middle-slope-positive",
        nargs="?",
        const=True,
        default=False,
        type=parse_bool_cli_arg,
    )
    parser.add_argument("--bb-require-price-above-vwap", nargs="?", const=True, default=False, type=parse_bool_cli_arg)
    parser.add_argument("--bb-enable-trailing-atr", nargs="?", const=True, default=False, type=parse_bool_cli_arg)
    parser.add_argument("--bb-trailing-atr-multiple", type=float, default=None)
    parser.add_argument("--bb-trail-after-atr-multiple", type=float, default=None)
    parser.add_argument("--donchian-lookback-bars", type=int, default=None)
    parser.add_argument(
        "--donchian-use-close-channel",
        choices=["true", "false"],
        default=None,
        help="Use closes instead of highs/lows for Donchian breakout channel.",
    )
    parser.add_argument("--donchian-volume-multiple", type=float, default=None)
    parser.add_argument("--donchian-atr-expansion-min", type=float, default=None)
    parser.add_argument("--donchian-atr-expansion-max", type=float, default=None)
    parser.add_argument(
        "--donchian-confirmation-mode",
        choices=["immediate_close", "next_bar_hold", "retest_hold"],
        default=None,
    )
    parser.add_argument(
        "--donchian-stop-mode",
        choices=["atr_stop", "breakout_level_stop", "donchian_mid_stop"],
        default=None,
    )
    parser.add_argument("--donchian-atr-stop-multiple", type=float, default=None)
    parser.add_argument(
        "--donchian-exit-mode",
        choices=["atr_tp", "trailing_atr", "donchian_mid_exit"],
        default=None,
    )
    parser.add_argument("--donchian-atr-tp-multiple", type=float, default=None)
    parser.add_argument(
        "--donchian-enable-trailing-atr",
        choices=["true", "false"],
        default=None,
        help="Enable/disable Donchian ATR trailing stop metadata.",
    )
    parser.add_argument("--donchian-trailing-atr-multiple", type=float, default=None)
    parser.add_argument("--donchian-max-hold-bars", type=int, default=None)
    parser.add_argument("--donchian-cooldown-bars", type=int, default=None)
    parser.add_argument(
        "--enabled-strategies",
        default=None,
        help="Comma-separated strategy ids for orchestrated runs (ema_momentum,vwap_mr,bb_squeeze,donchian_breakout).",
    )
    args = parser.parse_args(argv)

    # Asset-market override (re-import config so the crypto preset re-applies).
    if args.asset_market is not None:
        os.environ["ASSET_MARKET"] = str(args.asset_market)
        import importlib
        import config as _cfg
        importlib.reload(_cfg)
        globals()["config"] = _cfg
        refresh_intraday_config_aliases()

    if args.tp_mode is not None:
        config.EXECUTION.take_profit_mode = args.tp_mode
    if args.tp_rr_multiple is not None:
        config.EXECUTION.take_profit_rr_multiple = float(args.tp_rr_multiple)
    apply_intraday_cli_overrides(args)

    from backtest.backtester import AllocationBacktester, print_backtest_header
    from backtest.stress_test import StressTester

    symbols = [s.strip().upper() for s in str(args.symbols).split(",") if s.strip()]
    if not symbols:
        raise ValueError("--symbols must include at least one symbol")

    start = datetime.strptime(args.start, "%Y-%m-%d")
    end = datetime.strptime(args.end, "%Y-%m-%d")

    def _make_backtester() -> AllocationBacktester:
        kw: Dict[str, Any] = dict(
            mode=args.mode,
            signal_eval_interval_minutes=args.signal_eval_interval_minutes,
            validation_window_days=args.validation_window_days,
            cache_enabled=(False if args.no_cache else None),
            force_refresh_cache=(True if args.force_refresh_cache else None),
            cache_dir=args.cache_dir,
            simulate_exits=(False if args.no_simulate_exits else True),
        )
        if args.rebalance_threshold is not None:
            kw["rebalance_threshold"] = float(args.rebalance_threshold)
        if args.initial_capital is not None:
            kw["initial_capital"] = float(args.initial_capital)
        if args.train_window is not None:
            kw["train_window"] = int(args.train_window)
        if args.test_window is not None:
            kw["test_window"] = int(args.test_window)
        if args.step_size is not None:
            kw["step_size"] = int(args.step_size)
        if args.commission_pct is not None:
            kw["commission_pct"] = float(args.commission_pct)
        if args.strategy is not None:
            kw["intraday_strategy"] = str(args.strategy)
        if args.fast_regime_only:
            kw["fast_regime_only"] = True
        if args.signal_timeframe is not None:
            tf = str(args.signal_timeframe).lower()
            kw["signal_timeframe"] = "1Min" if tf in ("1m", "1min") else "5Min"
            kw["intraday_bar_minutes"] = 1 if tf in ("1m", "1min") else 5
        return AllocationBacktester(**kw)

    if len(symbols) > 1:
        logger.info(
            "Multi-symbol backtest: %d symbols (%s) — running each independently",
            len(symbols),
            ",".join(symbols),
        )

    last_failure: Optional[Exception] = None
    for sym in symbols:
        bt = _make_backtester()
        print_backtest_header(sym, start, end, args.compare)
        try:
            if args.stress_test:
                st = StressTester(bt)
                st.run_all(symbol=sym, start=start, end=end)
            else:
                bt.run(symbol=sym, start=start, end=end, compare=bool(args.compare))
        except Exception as exc:
            logger.error("backtest failed symbol=%s err=%s", sym, exc)
            last_failure = exc
    if last_failure is not None and len(symbols) == 1:
        raise last_failure


def _run_fast_sweep_cli(argv: list[str]) -> None:
    from backtest.fast_intraday_sweeper import run_fast_sweep_cli

    run_fast_sweep_cli(argv)


if __name__ == "__main__":
    setup_logging()
    parser = argparse.ArgumentParser(description="Trading bot runtime")
    parser.add_argument("--dry-run", action="store_true", help="Full pipeline, no orders")
    parser.add_argument("--backtest", action="store_true", help="Walk-forward backtester")
    parser.add_argument("--fast-sweep", action="store_true", help="Fast intraday parameter sweep")
    parser.add_argument("--train-only", action="store_true", help="Train HMM and exit")
    parser.add_argument("--stress-test", action="store_true", help="Run stress testing scenarios")
    parser.add_argument("--compare", action="store_true", help="Benchmark comparisons")
    parser.add_argument("--dashboard", action="store_true", help="Show dashboard logs for running instance")
    args, remaining = parser.parse_known_args(sys.argv[1:])

    if args.backtest:
        backtest_argv = list(remaining)
        if args.compare:
            backtest_argv.append("--compare")
        if args.stress_test:
            backtest_argv.append("--stress-test")
        _run_backtest_cli(backtest_argv)
        sys.exit(0)

    if args.fast_sweep:
        _run_fast_sweep_cli(list(remaining))
        sys.exit(0)

    system = TradingSystem(dry_run=bool(args.dry_run), dashboard=bool(args.dashboard))

    if args.train_only:
        logger.info(
            "HMM train-only: ASSET_MARKET=%s training_symbol=%s model_dir=%s (crypto uses UTC daily bars from Alpaca)",
            getattr(config, "ASSET_MARKET", "equities"),
            config.HMM.training_symbol,
            config.HMM.model_dir,
        )
        system._load_or_train_hmm(force_retrain=True)
        logger.info("Train-only complete")
        sys.exit(0)

    def _handle_shutdown(signum: int, _frame: object) -> None:
        reason = signal.Signals(signum).name if signum else "manual"
        system.shutdown(reason)
        sys.exit(0)

    signal.signal(signal.SIGINT, _handle_shutdown)
    signal.signal(signal.SIGTERM, _handle_shutdown)

    system.startup()
    system.run()
