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
import signal
import sys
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

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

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


# ------------------------------------------------------------------
# Scheduled jobs
# ------------------------------------------------------------------


def premarket_scan() -> None:
    """08:00 ET — Filter watchlist by ATR and volume."""
    global active_symbols
    logger.info("=== Pre-market scan starting ===")
    position_manager.reset_daily_state()
    active_symbols = signal_engine.premarket_scan(config.WATCHLIST)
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
    if not active_symbols:
        logger.debug("No active symbols — skipping evaluation")
        return

    if not position_manager.can_trade():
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
            signal = signal_engine.evaluate_signals(df, sentiment_score)

            if signal is None or signal["direction"] is None:
                continue

            # Double-check can_trade before submitting
            if not position_manager.can_trade():
                logger.info("Kill switch activated mid-loop — stopping")
                break

            if position_manager.pdt_trades_remaining() <= 0:
                logger.warning("PDT guard: 0 trades remaining — skipping %s", symbol)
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
