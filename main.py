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
from typing import Any, Dict, List, Optional

import pandas as pd
from ta.volatility import AverageTrueRange

import config
from backtest.backtester import AllocationBacktester, print_backtest_header
from backtest.stress_test import StressTester
from broker.alpaca_client import AlpacaClient
from broker.order_executor import BrokerOrderExecutor
from broker.position_manager import BrokerPositionManager
from core.regime_strategies import Direction, StrategyOrchestrator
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

logger = logging.getLogger(__name__)
assessment_logger = logging.getLogger("bot.assessment")


def setup_logging() -> None:
    os.makedirs(LOG_DIR, exist_ok=True)
    formatter = logging.Formatter(LOG_FORMAT, datefmt=LOG_DATEFMT)
    root = logging.getLogger()
    root.setLevel(logging.INFO)
    root.handlers = []

    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(formatter)
    root.addHandler(sh)

    fh = logging.FileHandler(os.path.join(LOG_DIR, f"bot_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"), encoding="utf-8")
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
        self.position_manager = BrokerPositionManager(alpaca_client=self.alpaca, circuit_breaker=self.risk_manager.circuit_breaker)

        self.hmm: Optional[VolatilityHmmEngine] = None
        self.strategy: Optional[StrategyOrchestrator] = None
        self.current_regime_state: Optional[Any] = None
        self.running = False
        self.pause_signals = False
        self.last_bar_received_at = datetime.now(timezone.utc)
        self.last_retrain_at: Optional[datetime] = None
        self.bar_events: "Queue[Any]" = Queue()
        self.quote_cache: Dict[str, Any] = {}
        self.bar_history: Dict[str, pd.DataFrame] = {}
        self.recent_signals: List[Dict[str, Any]] = []
        self.api_latency_ms: float = 0.0
        self._load_recent_history()

    def startup(self) -> None:
        logger.info("1) Loading config, connecting to Alpaca, verifying account")
        account = self.alpaca.get_account()
        logger.info("Account verified: status=%s equity=%s buying_power=%s", account.status, account.equity, account.buying_power)
        self.monitoring_logger.log_main("account_verified", self._monitoring_context(), event_payload={"status": str(account.status)})

        logger.info("2) Checking market hours")
        if not self.alpaca.is_market_open():
            logger.warning("Market out of hours: no new entries until open")
            self.event_notifier.notify_api_lost("Market currently out of hours", self._monitoring_context())

        logger.info("3) Loading/training HMM")
        self._load_or_train_hmm()

        logger.info("4) Initializing risk manager with Alpaca portfolio")
        _ = self._build_portfolio_state()

        logger.info("5) Initializing position tracker and syncing positions")
        self.position_manager.sync_on_startup()

        logger.info("6) Checking state snapshot")
        self._load_state_snapshot()

        logger.info("7) Starting websocket market feeds")
        self._start_feeds()

        logger.info("8) System state summary")
        self._print_system_state()
        self._write_dashboard_state()
        logger.info("System Online")

    def run(self) -> None:
        self.running = True
        while self.running:
            try:
                bar = self.bar_events.get(timeout=1.0)
                self.last_bar_received_at = datetime.now(timezone.utc)
                self._on_new_bar(bar)
                self._check_feed_health()
                self._maybe_weekly_retrain()
            except Empty:
                self._check_feed_health()
            except Exception as exc:
                logger.error("Unhandled runtime error: %s", exc)
                logger.error(traceback.format_exc())
                self._save_state_snapshot()
                self.monitoring_logger.log_alert("unhandled_runtime_exception", self._monitoring_context(), event_payload={"error": str(exc)})
                self.notifier.notify_kill_switch("Unhandled runtime exception", self.trade_logger.get_daily_pnl())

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

        features = self._compute_features(symbol)
        if features is None:
            return

        prev_regime = str(getattr(self.current_regime_state, "label", "unknown"))
        regime_state = self._predict_regime(features)
        if regime_state is None:
            return
        new_regime = str(getattr(regime_state, "label", "unknown"))
        if new_regime != prev_regime and prev_regime != "unknown":
            self.event_notifier.notify_regime_change(prev_regime, new_regime, self._monitoring_context())

        bars_map = {sym: df for sym, df in self.bar_history.items() if len(df) >= 250}
        if not bars_map:
            return
        self.strategy = self.strategy or StrategyOrchestrator(list(self.hmm._regime_infos))
        signals = self.strategy.generate_signals(
            symbols=list(bars_map.keys()),
            bars=bars_map,
            regime_state=regime_state,
            is_flickering=bool(regime_state.flickering),
            current_allocations_pct=self._current_allocations_pct(),
        )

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
                assessment_logger.info("symbol=%s decision=MODIFIED mods=%s", sig.symbol, "|".join(decision.modifications))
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
                    "symbol": sig.symbol,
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

        self._update_trailing_stops(regime_state)
        self._run_circuit_breaker_check(regime_state)
        day_pnl = self.trade_logger.get_daily_pnl()
        if abs(day_pnl) >= float(config.CAPITAL_USD) * 0.02:
            self.event_notifier.notify_large_pnl(day_pnl, float(config.CAPITAL_USD) * 0.02, self._monitoring_context())
        self._write_dashboard_state()
        if self.dashboard:
            self._refresh_dashboard(regime_state, signals)

    def _compute_features(self, symbol: str) -> Optional[pd.DataFrame]:
        bars = self.bar_history.get(symbol)
        if bars is None or len(bars) < max(config.HMM.min_train_bars, 260):
            return None
        z, lr = build_hmm_feature_matrix(bars, zscore_window=config.HMM.feature_zscore_window)
        clean_z, _ = dropna_features_and_return(z, lr)
        if clean_z.empty:
            return None
        return clean_z

    def _predict_regime(self, features: pd.DataFrame) -> Optional[Any]:
        if self.hmm is None:
            return None
        try:
            x_last = features.to_numpy(dtype=float)[-1]
            regime = self.hmm.update_online(x_last)
            self.current_regime_state = regime
            return regime
        except Exception as exc:
            logger.error("HMM error; holding current regime: %s", exc)
            self.monitoring_logger.log_alert("hmm_error_hold_regime", self._monitoring_context(), event_payload={"error": str(exc)})
            return self.current_regime_state

    def _run_circuit_breaker_check(self, regime_state: Any) -> None:
        state = self._build_portfolio_state()
        status = self.risk_manager.circuit_breaker.check(state, hmm_regime=getattr(regime_state, "label", "unknown"))
        if status.halt_active and not self.dry_run:
            logger.warning("Circuit breaker halt active; flattening positions")
            self.event_notifier.notify_circuit_breaker("halt_active", state.drawdown, self._monitoring_context())
            self.order_executor.close_all_positions()

    def _update_trailing_stops(self, regime_state: Any) -> None:
        if self.dry_run:
            return
        mult = 2.5
        reg = str(getattr(regime_state, "label", "")).lower()
        if "high" in reg or "crash" in reg:
            mult = 1.5
        elif "mid" in reg or "neutral" in reg:
            mult = 2.0

        for sym, pos in self.position_manager.positions.items():
            bars = self.bar_history.get(sym)
            if bars is None or len(bars) < 20:
                continue
            atr = AverageTrueRange(
                high=bars["high"].astype(float),
                low=bars["low"].astype(float),
                close=bars["close"].astype(float),
                window=14,
            ).average_true_range().iloc[-1]
            if pd.isna(atr):
                continue
            if pos.side == "long":
                new_stop = float(pos.current_price) - (float(atr) * mult)
                self.order_executor.modify_stop(sym, new_stop)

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
        peak = float(getattr(account, "last_equity", account.equity))
        eq = float(account.equity)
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
            flicker_rate=float(self.hmm.get_regime_flicker_rate() if self.hmm else 0.0),
            daily_trades_count=len(self.trade_logger.get_trades_today()),
            recent_signals=[],
        )

    def _current_allocations_pct(self) -> Dict[str, float]:
        state = self._build_portfolio_state()
        eq = max(state.equity, 1e-9)
        return {p.symbol: float(p.market_value) / eq for p in state.positions}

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
        if self.last_retrain_at and (datetime.now(timezone.utc) - self.last_retrain_at) < timedelta(days=7):
            return
        if self.last_retrain_at is None:
            return
        logger.info("Weekly retrain trigger")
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
            self.strategy = StrategyOrchestrator(list(self.hmm._regime_infos))
            logger.info("Loaded HMM model from %s", MODEL_PATH)
            return

        symbol = config.WATCHLIST[0] if config.WATCHLIST else "SPY"
        end = datetime.now(timezone.utc)
        required_clean_rows = int(config.HMM.min_model_train_bars)
        feature_warmup_rows = int(config.HMM.feature_zscore_window)
        target_trading_rows = required_clean_rows + feature_warmup_rows + 20
        lookback_days = max(1300, int(target_trading_rows / 0.60))
        start = end - timedelta(days=lookback_days)
        from alpaca.data.timeframe import TimeFrame

        bars = self.market_data.get_historical_bars(symbol=symbol, timeframe=TimeFrame.Day, start=start, end=end)
        z, lr = build_hmm_feature_matrix(bars, zscore_window=config.HMM.feature_zscore_window)
        clean_z, clean_lr = dropna_features_and_return(z, lr)
        if len(clean_z) < config.HMM.min_model_train_bars:
            raise RuntimeError(f"Not enough bars to train HMM ({len(clean_z)} rows)")
        self.hmm = VolatilityHmmEngine()
        self.hmm.fit(clean_z.to_numpy(dtype=float), clean_lr.to_numpy(dtype=float))
        self.hmm.save(MODEL_PATH)
        self.strategy = StrategyOrchestrator(list(self.hmm._regime_infos))
        self.last_retrain_at = datetime.now(timezone.utc)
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
                self.bar_history[sym] = bars.tail(4000).copy()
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
        self.position_manager.update_position_mark(symbol, float(getattr(bar, "close", 0.0)), getattr(self.current_regime_state, "label", None))

    def _save_state_snapshot(self) -> None:
        payload = {
            "saved_at": datetime.now(timezone.utc).isoformat(),
            "dry_run": self.dry_run,
            "pause_signals": self.pause_signals,
            "current_regime": asdict(self.current_regime_state) if self.current_regime_state is not None else None,
            "positions": {k: asdict(v) for k, v in self.position_manager.positions.items()},
            "circuit_breakers": self.risk_manager.circuit_breaker.get_history(),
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
            logger.info("Recovered state snapshot from %s (saved_at=%s)", STATE_SNAPSHOT_PATH, snap.get("saved_at"))
        except Exception as exc:
            logger.warning("Failed to load state snapshot: %s", exc)

    def _refresh_dashboard(self, regime_state: Any, signals: List[Any]) -> None:
        logger.info(
            "[Dashboard] regime=%s confidence=%.3f flicker=%.0f positions=%d signals=%d",
            getattr(regime_state, "label", "unknown"),
            float(getattr(regime_state, "probability", 0.0)),
            float(self.hmm.get_regime_flicker_rate() if self.hmm else 0.0),
            len(self.position_manager.positions),
            len(signals),
        )
        flicker = float(self.hmm.get_regime_flicker_rate() if self.hmm else 0.0)
        if flicker > float(config.HMM.flicker_threshold):
            self.event_notifier.notify_flicker_exceeded(
                flicker_rate=flicker,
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
        state = RichDashboardState(
            regime=str(getattr(reg, "label", "UNKNOWN")),
            probability=float(getattr(reg, "probability", 0.0)),
            stability_bars=int(getattr(reg, "consecutive_bars", 0)),
            flicker_rate=float(self.hmm.get_regime_flicker_rate() if self.hmm else 0.0),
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
            hmm_last_trained=(
                self.last_retrain_at.strftime("%Y-%m-%d %H:%M UTC")
                if self.last_retrain_at is not None
                else "loaded"
            ),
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
        logger.info(
            "Session summary: trades_today=%d daily_pnl=%.2f weekly_pnl=%.2f open_positions=%d",
            len(self.trade_logger.get_trades_today()),
            self.trade_logger.get_daily_pnl(),
            self.trade_logger.get_weekly_pnl(),
            len(self.position_manager.positions),
        )


def _run_backtest_cli(argv: list[str]) -> None:
    parser = argparse.ArgumentParser(description="Allocation walk-forward backtest")
    parser.add_argument("--symbols", required=True, help="Comma-separated symbols (first symbol is used)")
    parser.add_argument("--start", required=False, default="2019-01-01", help="YYYY-MM-DD")
    parser.add_argument("--end", required=False, default="2024-12-31", help="YYYY-MM-DD")
    parser.add_argument("--compare", action="store_true", help="Run benchmark comparisons")
    parser.add_argument("--stress-test", action="store_true", help="Run stress testing scenarios")
    args = parser.parse_args(argv)

    from backtest.backtester import AllocationBacktester, print_backtest_header
    from backtest.stress_test import StressTester

    symbols = [s.strip().upper() for s in str(args.symbols).split(",") if s.strip()]
    if not symbols:
        raise ValueError("--symbols must include at least one symbol")
    symbol = symbols[0]

    start = datetime.strptime(args.start, "%Y-%m-%d")
    end = datetime.strptime(args.end, "%Y-%m-%d")
    bt = AllocationBacktester()
    print_backtest_header(symbol, start, end, args.compare)

    if args.stress_test:
        st = StressTester(bt)
        st.run_all(symbol=symbol, start=start, end=end)
    else:
        bt.run(symbol=symbol, start=start, end=end, compare=bool(args.compare))


if __name__ == "__main__":
    setup_logging()
    parser = argparse.ArgumentParser(description="Trading bot runtime")
    parser.add_argument("--dry-run", action="store_true", help="Full pipeline, no orders")
    parser.add_argument("--backtest", action="store_true", help="Walk-forward backtester")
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

    system = TradingSystem(dry_run=bool(args.dry_run), dashboard=bool(args.dashboard))

    if args.train_only:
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
