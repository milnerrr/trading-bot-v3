"""Entry point / APScheduler loop for the AI trading bot.

Schedule (all times ET):
    08:00  Pre-market — reset daily state; Discord shows full WATCHLIST for the session
    09:30  Market open — start trading loop
    Every 60s  Sync positions, check kill switches
    Every 5min  Assess every symbol in config.WATCHLIST; evaluate signals, enter trades
    15:30  Begin EOD monitoring — no new entries
    15:45  Force close all positions
    16:15  Generate and send daily P&L report to Discord
"""

import logging
import os
import signal
import sys
from datetime import datetime, timezone
from logging.handlers import RotatingFileHandler

import pandas as pd
import pytz
from apscheduler.schedulers.background import BackgroundScheduler
from apscheduler.triggers.cron import CronTrigger
from apscheduler.triggers.interval import IntervalTrigger

import config
from backtest_diagnostics import (
    REJECT_NONE,
    extract_side_flags,
    format_signal_check_line,
    _vol_ratio,
)
from backtester import _backtest_side_decision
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

_live_verbose_logged = 0


def _log_live_verbose_signal(symbol: str, signal: dict) -> None:
    """Optional [SignalCheck] lines for live (cap per session). Does not affect trading logic."""
    global _live_verbose_logged
    if not config.LIVE_VERBOSE_SIGNALS:
        return
    if _live_verbose_logged >= config.LIVE_VERBOSE_MAX_ROWS_PER_SESSION:
        return

    bar_time = datetime.now(timezone.utc)
    trend_blocked = bool(signal.get("trend_filter_blocked"))
    final_dir = signal.get("direction")
    atr = float(signal["atr"])
    rsi_val = float(signal["rsi"])
    min_atr_sym = float(config.get_min_atr(symbol))
    vol_mult_cfg = float(config.get_config_value(symbol, "volume_multiplier"))
    allowed = set(config.get_allowed_trade_directions(symbol))
    adx_v = signal.get("adx")
    vol_avg = signal["vol_avg20"]
    volume = float(signal["volume"])
    vr = _vol_ratio(volume, vol_avg)
    long_c = int(sum(signal["long_signals"].values()))
    short_c = int(sum(signal["short_signals"].values()))
    req = int(signal["confluence_required"])
    atr_ok = atr >= min_atr_sym
    trade_opened = bool(final_dir) and atr_ok
    open_side = final_dir if trade_opened else None
    close = float(signal["close"])

    for side in ("long", "short"):
        if _live_verbose_logged >= config.LIVE_VERBOSE_MAX_ROWS_PER_SESSION:
            break
        sig_map = signal[f"{side}_signals"]
        rsi_b, vol_b, sent_b, directional_b, talib_b = extract_side_flags(sig_map)
        pc = long_c if side == "long" else short_c
        dec, rreason = _backtest_side_decision(
            side,
            long_c,
            short_c,
            req,
            allowed,
            trend_blocked,
            final_dir,
            trade_opened,
            open_side,
            atr,
            min_atr_sym,
        )
        line = format_signal_check_line(
            ts=bar_time,
            ticker=symbol,
            direction=side,
            close=close,
            atr=atr,
            rsi_val=rsi_val,
            sentiment=float(signal["sentiment"]),
            vol_ratio=vr,
            adx=adx_v if adx_v is not None and pd.notna(adx_v) else None,
            signal_rsi=rsi_b,
            signal_volume=vol_b,
            signal_sentiment=sent_b,
            signal_atr=atr_ok,
            signal_directional=directional_b,
            signal_talib_adx=talib_b,
            passed=pc,
            required=req,
            decision=dec,
            reject_reason=rreason if dec == "REJECT" else REJECT_NONE,
            volume_multiplier=vol_mult_cfg,
        )
        logger.info("%s", line)
        _live_verbose_logged += 1

# Shared instances
trade_logger = TradeLogger()
notifier = Notifier()
executor = OrderExecutor()
position_manager = PositionManager(
    trade_logger=trade_logger, notifier=notifier, executor=executor
)
signal_engine = SignalEngine()
sentiment_analyzer = SentimentAnalyzer()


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


# ------------------------------------------------------------------
# Scheduled jobs
# ------------------------------------------------------------------


def premarket_scan() -> None:
    """08:00 ET — Reset daily state and announce the full evaluation universe (config.WATCHLIST)."""
    logger.info("=== Pre-market — daily reset & session universe ===")
    position_manager.reset_daily_state()
    universe = list(config.WATCHLIST)
    logger.info("5-minute evaluation universe (full watchlist): %s", universe)
    notifier.notify_active_symbols(
        universe,
        config.WATCHLIST,
        scan_label="Pre-market (08:00 ET) — today's universe",
    )


def market_open() -> None:
    """09:30 ET — Log market open."""
    logger.info("=== Market open — trading session started ===")
    logger.info("Mode: %s | Capital: $%s | PDT remaining: %d",
                config.MODE, config.CAPITAL_USD, position_manager.pdt_trades_remaining())
    notifier.notify_market_open(
        mode=config.MODE,
        capital_usd=config.CAPITAL_USD,
        pdt_remaining=position_manager.pdt_trades_remaining(),
    )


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
    ensure_assessment_logging()
    if not config.WATCHLIST:
        logger.warning("config.WATCHLIST is empty — skipping evaluation")
        return

    can = position_manager.can_trade()
    if not can:
        logger.info("Cannot trade — kill switch or limit active")
        return

    for symbol in config.WATCHLIST:
        try:
            symbol_confluence_required = config.get_signal_confluence(symbol)
            confluence_total_slots = config.get_confluence_max_slots(symbol)
            # Skip if we already hold this symbol
            if position_manager.has_position(symbol):
                continue

            # Get sentiment (skipped when USE_SENTIMENT=false)
            if config.USE_SENTIMENT:
                sentiment_score = sentiment_analyzer.get_sentiment(symbol)
            else:
                sentiment_score = float(config.SENTIMENT_NEUTRAL_SCORE)

            # Fetch bars and evaluate signals
            df = signal_engine.fetch_bars(symbol, limit=100)
            if df is None:
                reason = "No market bars returned"
                notifier.notify_assessment(
                    symbol=symbol,
                    sentiment=sentiment_score,
                    long_count=0,
                    short_count=0,
                    confluence_required=symbol_confluence_required,
                    decision="skip",
                    reason=reason,
                    confluence_total_slots=confluence_total_slots,
                )
                assessment_logger.info(
                    "symbol=%s decision=SKIP reason=%s long=0 short=0 sentiment=%.2f",
                    symbol, reason, sentiment_score,
                )
                continue

            signal = signal_engine.evaluate_signals(df, sentiment_score, symbol=symbol)
            if signal is None:
                reason = "Insufficient indicator data"
                notifier.notify_assessment(
                    symbol=symbol,
                    sentiment=sentiment_score,
                    long_count=0,
                    short_count=0,
                    confluence_required=symbol_confluence_required,
                    decision="skip",
                    reason=reason,
                    confluence_total_slots=confluence_total_slots,
                )
                assessment_logger.info(
                    "symbol=%s decision=SKIP reason=%s long=0 short=0 sentiment=%.2f",
                    symbol, reason, sentiment_score,
                )
                continue

            long_count = sum(signal["long_signals"].values())
            short_count = sum(signal["short_signals"].values())

            _log_live_verbose_signal(symbol, signal)

            if signal["direction"] is None:
                if signal.get("trend_filter_blocked"):
                    reason = "Trend filter blocked trade (price vs EMA)"
                else:
                    slots = signal["confluence_total_slots"]
                    reason = (
                        f"No confluence reached (long={long_count}/{slots}, short={short_count}/{slots}, "
                        f"required={symbol_confluence_required})"
                    )
                notifier.notify_assessment(
                    symbol=symbol,
                    sentiment=sentiment_score,
                    long_count=long_count,
                    short_count=short_count,
                    confluence_required=symbol_confluence_required,
                    decision="skip",
                    reason=reason,
                    confidence=signal["confidence"],
                    close=signal["close"],
                    rsi=signal["rsi"],
                    confluence_total_slots=signal["confluence_total_slots"],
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
                    confluence_required=symbol_confluence_required,
                    decision="skip",
                    reason=reason,
                    direction=direction,
                    confidence=signal["confidence"],
                    close=signal["close"],
                    rsi=signal["rsi"],
                    confluence_total_slots=signal["confluence_total_slots"],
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
                    confluence_required=symbol_confluence_required,
                    decision="skip",
                    reason=reason,
                    direction=direction,
                    confidence=signal["confidence"],
                    close=signal["close"],
                    rsi=signal["rsi"],
                    confluence_total_slots=signal["confluence_total_slots"],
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

            adx_log = signal.get("adx")
            adx_part = f"{float(adx_log):.2f}" if adx_log is not None else "n/a"
            logger.info(
                "Signal: %s %s | confidence=%d/%d | RSI=%.1f | sentiment=%.2f | ADX=%s",
                direction.upper(), symbol, signal["confidence"], signal["confluence_total_slots"],
                signal["rsi"], sentiment_score, adx_part,
            )

            # Submit bracket order
            order = executor.submit_bracket_order(
                symbol=symbol,
                side=direction,
                price=price,
                atr=atr,
                confluence=signal["confidence"],
            )

            if order is None:
                reason = executor.last_order_skip_reason or "Order submission failed"
                notifier.notify_assessment(
                    symbol=symbol,
                    sentiment=sentiment_score,
                    long_count=long_count,
                    short_count=short_count,
                    confluence_required=symbol_confluence_required,
                    decision="skip",
                    reason=reason,
                    direction=direction,
                    confidence=signal["confidence"],
                    close=signal["close"],
                    rsi=signal["rsi"],
                    confluence_total_slots=signal["confluence_total_slots"],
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
            trig = signal["long_signals" if direction == "long" else "short_signals"]
            trigger_str = (
                f"vwap={trig['vwap']},ema={trig['ema_cross']},rsi={trig['rsi']},"
                f"vol={trig['volume']}"
                + (f",sent={trig['sentiment']}" if "sentiment" in trig else "")
                + (f",talib_adx={trig['talib_adx']}" if "talib_adx" in trig else "")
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
                confluence_required=symbol_confluence_required,
                decision="buy",
                reason="Confluence met and order submitted",
                direction=direction,
                confidence=signal["confidence"],
                close=signal["close"],
                rsi=signal["rsi"],
                confluence_total_slots=signal["confluence_total_slots"],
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
                      id="premarket_scan", name="Pre-market (daily reset + universe)")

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
    max_chk = config.get_confluence_max_slots(None)
    logger.info(
        "Signal confluence: %d of up to %d checks | TA-Lib=%s mode=%s ADX period=%d min=%s",
        config.SIGNAL_CONFLUENCE,
        max_chk,
        config.USE_TALIB,
        config.TALIB_CONFIRMATION_MODE,
        config.ADX_PERIOD,
        config.ADX_MIN,
    )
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
