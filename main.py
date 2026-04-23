"""Entry point / APScheduler loop for the AI trading bot.

Schedule (all times ET):
    08:00  Pre-market scan — filter watchlist by ATR and news
    09:30  Market open — start trading loop
    Every 60s  Sync positions, check kill switches
    Every 5min  Calculate indicators, evaluate signals, enter trades
    15:30  Begin EOD monitoring — no new entries
    15:45  Force close all positions
    16:15  Generate and send daily P&L report to Discord
"""

import logging
import os
import signal
import sys
import time
from datetime import datetime
from logging.handlers import RotatingFileHandler
from typing import List

import pytz
from apscheduler.schedulers.background import BackgroundScheduler
from apscheduler.triggers.cron import CronTrigger
from apscheduler.triggers.interval import IntervalTrigger

import config
from logger import TradeLogger
from notifier import Notifier
from order_executor import OrderExecutor
from position_manager import PositionManager
from sentiment import SentimentAnalyzer
from signal_engine import SignalEngine

LOG_FORMAT = "%(asctime)s [%(levelname)s] %(name)s: %(message)s"
LOG_DATEFMT = "%Y-%m-%d %H:%M:%S"
LOG_DIR = os.path.join(os.path.dirname(__file__), "data", "logs")
BOT_LOG_FILE = os.path.join(LOG_DIR, "bot.log")
ASSESSMENT_LOG_FILE = os.path.join(LOG_DIR, "assessments.log")

logger = logging.getLogger(__name__)
assessment_logger = logging.getLogger("bot.assessment")

ET = pytz.timezone("US/Eastern")

# Shared instances
trade_logger = TradeLogger()
notifier = Notifier()
executor = OrderExecutor()
position_manager = PositionManager(
    trade_logger=trade_logger, notifier=notifier, executor=executor
)
signal_engine = SignalEngine()
sentiment_analyzer = SentimentAnalyzer()

# Active watchlist (filtered during pre-market scan)
active_symbols: List[str] = []

# Throttle "no active symbols" INFO spam when watchlist stays empty all day.
_last_empty_active_log_ts: float = 0.0


def setup_logging() -> None:
    """Configure console + rotating file logs for bot runtime and assessments."""
    os.makedirs(LOG_DIR, exist_ok=True)
    formatter = logging.Formatter(LOG_FORMAT, datefmt=LOG_DATEFMT)

    root_logger = logging.getLogger()
    root_logger.setLevel(logging.INFO)
    root_logger.handlers = []

    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(formatter)
    root_logger.addHandler(console_handler)

    bot_file_handler = RotatingFileHandler(
        BOT_LOG_FILE, maxBytes=5 * 1024 * 1024, backupCount=5
    )
    bot_file_handler.setFormatter(formatter)
    root_logger.addHandler(bot_file_handler)

    assessment_logger.setLevel(logging.INFO)
    assessment_logger.propagate = False
    assessment_logger.handlers = []
    assessment_file_handler = RotatingFileHandler(
        ASSESSMENT_LOG_FILE, maxBytes=5 * 1024 * 1024, backupCount=5
    )
    assessment_file_handler.setFormatter(formatter)
    assessment_logger.addHandler(assessment_file_handler)


def ensure_assessment_logging() -> None:
    """Attach assessments.log handler if missing (e.g. manual evaluate_and_trade in a -c one-liner)."""
    if assessment_logger.handlers:
        return
    os.makedirs(LOG_DIR, exist_ok=True)
    formatter = logging.Formatter(LOG_FORMAT, datefmt=LOG_DATEFMT)
    assessment_logger.setLevel(logging.INFO)
    assessment_logger.propagate = False
    fh = RotatingFileHandler(
        ASSESSMENT_LOG_FILE, maxBytes=5 * 1024 * 1024, backupCount=5
    )
    fh.setFormatter(formatter)
    assessment_logger.addHandler(fh)


def _qualified_symbols_from_premarket_scan() -> List[str]:
    """Symbols passing ATR pre-market filter (no daily reset)."""
    return signal_engine.premarket_scan(config.WATCHLIST)


def catch_up_active_symbols_if_empty() -> None:
    """If the process starts after 08:00 ET, the cron pre-market job was missed — scan without daily reset."""
    global active_symbols
    if active_symbols:
        return
    now_et = datetime.now(ET)
    if now_et.weekday() >= 5:
        return
    minutes = now_et.hour * 60 + now_et.minute
    if minutes < 8 * 60 or minutes >= 16 * 60:
        return
    logger.info(
        "Catch-up: active_symbols empty after startup — running watchlist scan "
        "(mid-session; not resetting daily state)"
    )
    active_symbols = _qualified_symbols_from_premarket_scan()
    logger.info("Active symbols after catch-up scan: %s", active_symbols)


# ------------------------------------------------------------------
# Scheduled jobs
# ------------------------------------------------------------------


def premarket_scan() -> None:
    """08:00 ET — Filter watchlist by ATR and volume."""
    global active_symbols
    logger.info("=== Pre-market scan starting ===")
    position_manager.reset_daily_state()
    active_symbols = _qualified_symbols_from_premarket_scan()
    logger.info("Active symbols for today: %s", active_symbols)


def market_open() -> None:
    """09:30 ET — Log market open."""
    logger.info("=== Market open — trading session started ===")
    logger.info("Mode: %s | Capital: $%s | PDT remaining: %d",
                config.MODE, config.CAPITAL_USD, position_manager.pdt_trades_remaining())


def sync_and_check() -> None:
    """Every 60s — Sync positions with Alpaca, check kill switches."""
    try:
        position_manager.sync()
        # can_trade() internally triggers kill switches and notifications
        can = position_manager.can_trade()
        logger.debug("Sync complete — can_trade=%s", can)
    except Exception as e:
        logger.error("Sync/check error: %s", e)


def evaluate_and_trade() -> None:
    """Every 5min — Calculate indicators, evaluate signals, enter trades."""
    global _last_empty_active_log_ts
    ensure_assessment_logging()
    if not active_symbols:
        now_ts = time.time()
        if now_ts - _last_empty_active_log_ts >= 3600:
            logger.info(
                "No active symbols — skipping evaluation "
                "(08:00 ET pre-market returned none, or process started before catch-up window)"
            )
            _last_empty_active_log_ts = now_ts
        return

    can = position_manager.can_trade()
    if not can:
        logger.info("Cannot trade — kill switch or limit active")
        return

    for symbol in active_symbols:
        try:
            # Skip if we already hold this symbol
            if position_manager.has_position(symbol):
                continue

            # Get sentiment
            sentiment_score = sentiment_analyzer.get_sentiment(symbol)

            # Fetch bars and evaluate signals
            df = signal_engine.fetch_bars(symbol, limit=100)
            if df is None:
                reason = "No market bars returned"
                notifier.notify_assessment(
                    symbol=symbol,
                    sentiment=sentiment_score,
                    long_count=0,
                    short_count=0,
                    confluence_required=config.SIGNAL_CONFLUENCE,
                    decision="skip",
                    reason=reason,
                )
                assessment_logger.info(
                    "symbol=%s decision=SKIP reason=%s long=0 short=0 sentiment=%.2f",
                    symbol, reason, sentiment_score,
                )
                continue

            signal = signal_engine.evaluate_signals(df, sentiment_score)
            if signal is None:
                reason = "Insufficient indicator data"
                notifier.notify_assessment(
                    symbol=symbol,
                    sentiment=sentiment_score,
                    long_count=0,
                    short_count=0,
                    confluence_required=config.SIGNAL_CONFLUENCE,
                    decision="skip",
                    reason=reason,
                )
                assessment_logger.info(
                    "symbol=%s decision=SKIP reason=%s long=0 short=0 sentiment=%.2f",
                    symbol, reason, sentiment_score,
                )
                continue

            long_count = sum(signal["long_signals"].values())
            short_count = sum(signal["short_signals"].values())

            if signal["direction"] is None:
                reason = (
                    f"No confluence reached (long={long_count}/5, short={short_count}/5, "
                    f"required={config.SIGNAL_CONFLUENCE})"
                )
                notifier.notify_assessment(
                    symbol=symbol,
                    sentiment=sentiment_score,
                    long_count=long_count,
                    short_count=short_count,
                    confluence_required=config.SIGNAL_CONFLUENCE,
                    decision="skip",
                    reason=reason,
                    confidence=signal["confidence"],
                    close=signal["close"],
                    rsi=signal["rsi"],
                )
                assessment_logger.info(
                    "symbol=%s decision=SKIP reason=%s direction=none confidence=%d long=%d short=%d sentiment=%.2f close=%.2f rsi=%.1f",
                    symbol,
                    reason,
                    signal["confidence"],
                    long_count,
                    short_count,
                    sentiment_score,
                    signal["close"],
                    signal["rsi"],
                )
                continue

            # Double-check can_trade before submitting
            if not position_manager.can_trade():
                reason = "Trade blocked by kill switch or risk limits"
                direction = signal["direction"]
                notifier.notify_assessment(
                    symbol=symbol,
                    sentiment=sentiment_score,
                    long_count=long_count,
                    short_count=short_count,
                    confluence_required=config.SIGNAL_CONFLUENCE,
                    decision="skip",
                    reason=reason,
                    direction=direction,
                    confidence=signal["confidence"],
                    close=signal["close"],
                    rsi=signal["rsi"],
                )
                assessment_logger.info(
                    "symbol=%s decision=SKIP reason=%s direction=%s confidence=%d long=%d short=%d sentiment=%.2f close=%.2f rsi=%.1f",
                    symbol,
                    reason,
                    direction,
                    signal["confidence"],
                    long_count,
                    short_count,
                    sentiment_score,
                    signal["close"],
                    signal["rsi"],
                )
                logger.info("Kill switch activated mid-loop — stopping")
                break

            if position_manager.pdt_trades_remaining() <= 0:
                reason = "PDT guard: 0 trades remaining"
                logger.warning("PDT guard: 0 trades remaining — skipping %s", symbol)
                direction = signal["direction"]
                notifier.notify_assessment(
                    symbol=symbol,
                    sentiment=sentiment_score,
                    long_count=long_count,
                    short_count=short_count,
                    confluence_required=config.SIGNAL_CONFLUENCE,
                    decision="skip",
                    reason=reason,
                    direction=direction,
                    confidence=signal["confidence"],
                    close=signal["close"],
                    rsi=signal["rsi"],
                )
                assessment_logger.info(
                    "symbol=%s decision=SKIP reason=%s direction=%s confidence=%d long=%d short=%d sentiment=%.2f close=%.2f rsi=%.1f",
                    symbol,
                    reason,
                    direction,
                    signal["confidence"],
                    long_count,
                    short_count,
                    sentiment_score,
                    signal["close"],
                    signal["rsi"],
                )
                break

            direction = signal["direction"]
            price = signal["close"]
            atr = signal["atr"]

            logger.info(
                "Signal: %s %s | confidence=%d/5 | RSI=%.1f | sentiment=%.2f",
                direction.upper(), symbol, signal["confidence"],
                signal["rsi"], sentiment_score,
            )

            # Submit bracket order
            order = executor.submit_bracket_order(
                symbol=symbol, side=direction, price=price, atr=atr
            )

            if order is None:
                reason = "Order submission failed"
                notifier.notify_assessment(
                    symbol=symbol,
                    sentiment=sentiment_score,
                    long_count=long_count,
                    short_count=short_count,
                    confluence_required=config.SIGNAL_CONFLUENCE,
                    decision="skip",
                    reason=reason,
                    direction=direction,
                    confidence=signal["confidence"],
                    close=signal["close"],
                    rsi=signal["rsi"],
                )
                assessment_logger.info(
                    "symbol=%s decision=SKIP reason=%s direction=%s confidence=%d long=%d short=%d sentiment=%.2f close=%.2f rsi=%.1f",
                    symbol,
                    reason,
                    direction,
                    signal["confidence"],
                    long_count,
                    short_count,
                    sentiment_score,
                    signal["close"],
                    signal["rsi"],
                )
                continue

            # Record position
            trigger_str = (
                f"vwap={signal['long_signals' if direction == 'long' else 'short_signals']['vwap']},"
                f"ema={signal['long_signals' if direction == 'long' else 'short_signals']['ema_cross']},"
                f"rsi={signal['long_signals' if direction == 'long' else 'short_signals']['rsi']},"
                f"vol={signal['long_signals' if direction == 'long' else 'short_signals']['volume']},"
                f"sent={signal['long_signals' if direction == 'long' else 'short_signals']['sentiment']}"
            )
            position_manager.add_position(
                symbol=symbol,
                qty=order["qty"],
                entry_price=order["price"],
                side=direction,
                stop=order["stop"],
                target=order["target"],
                trigger_signals=trigger_str,
                sentiment_score=sentiment_score,
            )

            # Record day trade (will be a day trade since we close same day)
            position_manager.record_day_trade()

            # Notify
            notifier.notify_entry(
                symbol=symbol,
                side=direction,
                entry=order["price"],
                stop=order["stop"],
                target=order["target"],
                pdt_remaining=position_manager.pdt_trades_remaining(),
            )
            notifier.notify_assessment(
                symbol=symbol,
                sentiment=sentiment_score,
                long_count=long_count,
                short_count=short_count,
                confluence_required=config.SIGNAL_CONFLUENCE,
                decision="buy",
                reason="Confluence met and order submitted",
                direction=direction,
                confidence=signal["confidence"],
                close=signal["close"],
                rsi=signal["rsi"],
            )
            assessment_logger.info(
                "symbol=%s decision=BUY reason=%s direction=%s confidence=%d long=%d short=%d sentiment=%.2f close=%.2f rsi=%.1f",
                symbol,
                "Confluence met and order submitted",
                direction,
                signal["confidence"],
                long_count,
                short_count,
                sentiment_score,
                signal["close"],
                signal["rsi"],
            )

        except Exception as e:
            logger.error("Error evaluating %s: %s", symbol, e)


def begin_eod_monitoring() -> None:
    """15:30 ET — No new entries."""
    logger.info("=== EOD monitoring — no new entries ===")
    position_manager.begin_eod_monitoring()


def force_close_all() -> None:
    """15:45 ET — Close all positions and cancel orders."""
    logger.info("=== EOD force close ===")
    position_manager.force_close_all()


def daily_report() -> None:
    """16:15 ET — Generate and send daily P&L report."""
    logger.info("=== Generating daily report ===")
    position_manager.generate_eod_report()


# ------------------------------------------------------------------
# Scheduler setup
# ------------------------------------------------------------------


def create_scheduler() -> BackgroundScheduler:
    """Build the APScheduler with all cron and interval jobs."""
    scheduler = BackgroundScheduler(timezone=ET)

    # Pre-market scan at 8:00 ET
    scheduler.add_job(premarket_scan, CronTrigger(hour=8, minute=0, timezone=ET),
                      id="premarket_scan", name="Pre-market scan")

    # Market open at 9:30 ET
    scheduler.add_job(market_open, CronTrigger(hour=9, minute=30, timezone=ET),
                      id="market_open", name="Market open")

    # Sync positions every 60s during market hours (9:30 - 16:00 ET)
    scheduler.add_job(sync_and_check, IntervalTrigger(seconds=60),
                      id="sync_and_check", name="Sync & kill switch check")

    # Evaluate signals every 5 minutes during market hours
    scheduler.add_job(evaluate_and_trade, IntervalTrigger(minutes=5),
                      id="evaluate_and_trade", name="Signal evaluation")

    # EOD monitoring at 15:30 ET
    scheduler.add_job(begin_eod_monitoring, CronTrigger(hour=15, minute=30, timezone=ET),
                      id="eod_monitoring", name="EOD monitoring")

    # Force close at 15:45 ET
    scheduler.add_job(force_close_all, CronTrigger(hour=15, minute=45, timezone=ET),
                      id="force_close", name="EOD force close")

    # Daily report at 16:15 ET
    scheduler.add_job(daily_report, CronTrigger(hour=16, minute=15, timezone=ET),
                      id="daily_report", name="Daily P&L report")

    return scheduler


# ------------------------------------------------------------------
# Entry point
# ------------------------------------------------------------------


def main() -> None:
    """Start the trading bot scheduler."""
    setup_logging()
    logger.info("=" * 60)
    logger.info("AI Trading Bot starting — Mode: %s", config.MODE)
    logger.info("Watchlist: %s", config.WATCHLIST)
    logger.info("Capital: $%s | Max position: %.0f%%", config.CAPITAL_USD, config.MAX_POSITION_SIZE * 100)
    logger.info("PDT limit: %d per rolling 5 days", config.MAX_DAY_TRADES_ROLLING_5_DAYS)
    logger.info("Signal confluence: %d of 5 required", config.SIGNAL_CONFLUENCE)
    logger.info("=" * 60)

    scheduler = create_scheduler()
    scheduler.start()
    logger.info("Scheduler started — jobs registered:")
    for job in scheduler.get_jobs():
        logger.info("  %s: %s", job.name, job.trigger)

    catch_up_active_symbols_if_empty()

    # Graceful shutdown
    def shutdown(signum, frame):
        logger.info("Shutdown signal received — cleaning up")
        scheduler.shutdown(wait=False)
        # Force close as safety net
        try:
            executor.close_all_positions()
        except Exception:
            pass
        logger.info("Bot stopped")
        sys.exit(0)

    signal.signal(signal.SIGINT, shutdown)
    signal.signal(signal.SIGTERM, shutdown)

    # Keep main thread alive
    try:
        while True:
            signal.pause()
    except (KeyboardInterrupt, SystemExit):
        shutdown(None, None)


if __name__ == "__main__":
    main()
