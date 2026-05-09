"""Entry point / APScheduler loop — market-regime scaffold (HMM + allocation wiring pending).

Schedule (all times ET):
    08:00  Pre-market — reset daily state; Discord shows configured universe
    09:30  Market open — log + Discord
    Every 60s  Sync positions, check kill switches
    Every N min  Regime evaluation stub (no orders; see MONITORING.regime_eval_interval_minutes)
    15:30  Begin EOD monitoring — no new entries
    15:45  Force close all positions
    16:15  Generate and send daily P&L report to Discord
"""

import atexit
import logging
import os
import signal
import sys
from datetime import datetime
from typing import Optional

import pytz
from apscheduler.schedulers.background import BackgroundScheduler
from apscheduler.triggers.cron import CronTrigger
from apscheduler.triggers.interval import IntervalTrigger

import config
from logger import TradeLogger
from notifier import Notifier
from order_executor import OrderExecutor
from position_manager import PositionManager

LOG_FORMAT = "%(asctime)s [%(levelname)s] %(name)s: %(message)s"
LOG_DATEFMT = "%Y-%m-%d %H:%M:%S"
LOG_DIR = os.path.join(os.path.dirname(__file__), "data", "logs")

_log_session_id: Optional[str] = None


def _session_log_id() -> str:
    """Lazy session stamp so bot + assessment logs stay paired for this process."""
    global _log_session_id
    if _log_session_id is None:
        _log_session_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    return _log_session_id


def _bot_log_path() -> str:
    return os.path.join(LOG_DIR, f"bot_{_session_log_id()}.log")


def _assessment_log_path() -> str:
    return os.path.join(LOG_DIR, f"assessments_{_session_log_id()}.log")


logger = logging.getLogger(__name__)
assessment_logger = logging.getLogger("bot.assessment")

ET = pytz.timezone("US/Eastern")

_shutdown_notified = False

trade_logger = TradeLogger()
notifier = Notifier()
executor = OrderExecutor()
position_manager = PositionManager(
    trade_logger=trade_logger,
    notifier=notifier,
    executor=executor,
)


def _shutdown_reason(signum: Optional[int]) -> str:
    """Human-readable reason for Discord/lifecycle logging."""
    if signum is None:
        return "KeyboardInterrupt / manual shutdown"
    try:
        return signal.Signals(signum).name
    except (ValueError, AttributeError):
        return f"signal {signum}"


def setup_logging() -> None:
    """Configure console + per-session file logs for bot runtime and assessments."""
    os.makedirs(LOG_DIR, exist_ok=True)
    formatter = logging.Formatter(LOG_FORMAT, datefmt=LOG_DATEFMT)

    root_logger = logging.getLogger()
    root_logger.setLevel(logging.INFO)
    root_logger.handlers = []

    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(formatter)
    root_logger.addHandler(console_handler)

    bot_file_handler = logging.FileHandler(_bot_log_path(), encoding="utf-8")
    bot_file_handler.setFormatter(formatter)
    root_logger.addHandler(bot_file_handler)

    assessment_logger.setLevel(logging.INFO)
    assessment_logger.propagate = False
    assessment_logger.handlers = []
    assessment_file_handler = logging.FileHandler(_assessment_log_path(), encoding="utf-8")
    assessment_file_handler.setFormatter(formatter)
    assessment_logger.addHandler(assessment_file_handler)


def ensure_assessment_logging() -> None:
    """Attach session assessments log handler if missing."""
    if assessment_logger.handlers:
        return
    os.makedirs(LOG_DIR, exist_ok=True)
    formatter = logging.Formatter(LOG_FORMAT, datefmt=LOG_DATEFMT)
    assessment_logger.setLevel(logging.INFO)
    assessment_logger.propagate = False
    fh = logging.FileHandler(_assessment_log_path(), encoding="utf-8")
    fh.setFormatter(formatter)
    assessment_logger.addHandler(fh)


# ------------------------------------------------------------------
# Scheduled jobs
# ------------------------------------------------------------------


def premarket_scan() -> None:
    """08:00 ET — Reset daily state and announce the configured universe."""
    logger.info("=== Pre-market — daily reset & session universe ===")
    position_manager.reset_daily_state()
    universe = list(config.WATCHLIST)
    logger.info("Tradable universe: %s", universe)
    notifier.notify_active_symbols(
        universe,
        list(config.BROKER.symbols),
        scan_label="Pre-market (08:00 ET) — today's universe",
    )


def market_open() -> None:
    """09:30 ET — Log market open."""
    logger.info("=== Market open — trading session started ===")
    slots = position_manager.entries_remaining_today()
    logger.info(
        "Mode: %s | Capital (model): $%s | Entry slots remaining today: %d / %d",
        config.MODE,
        config.CAPITAL_USD,
        slots,
        config.MAX_TRADES_PER_DAY,
    )
    notifier.notify_market_open(
        mode=config.MODE,
        capital_usd=config.CAPITAL_USD,
        entries_remaining_today=slots,
        max_entries_per_day=config.MAX_TRADES_PER_DAY,
    )


def sync_and_check() -> None:
    """Every 60s — Sync positions with Alpaca, check kill switches."""
    try:
        position_manager.sync()
        can = position_manager.can_trade()
        logger.debug("Sync complete — can_trade=%s", can)
    except Exception as e:
        logger.error("Sync/check error: %s", e)


def regime_evaluate_stub() -> None:
    """Periodic placeholder — logs only; no HMM inference or order submission yet."""
    ensure_assessment_logging()
    if not config.WATCHLIST:
        logger.warning("config.WATCHLIST is empty — skipping regime stub")
        return

    if not executor._is_market_open():
        logger.debug("Market closed — skipping regime stub")
        return

    if not position_manager.can_trade():
        logger.debug("Cannot trade — kill switch or limit active (regime stub skipped)")
        return

    msg = (
        "regime strategy not implemented — "
        f"universe={len(config.WATCHLIST)} symbols | "
        f"HMM n_candidates={config.HMM.n_candidates}"
    )
    logger.info("[RegimeStub] %s", msg)
    assessment_logger.info("portfolio decision=SKIP reason=%s", msg)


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

    scheduler.add_job(
        premarket_scan,
        CronTrigger(hour=8, minute=0, timezone=ET),
        id="premarket_scan",
        name="Pre-market (daily reset + universe)",
    )

    scheduler.add_job(
        market_open,
        CronTrigger(hour=9, minute=30, timezone=ET),
        id="market_open",
        name="Market open",
    )

    scheduler.add_job(
        sync_and_check,
        IntervalTrigger(seconds=60),
        id="sync_and_check",
        name="Sync & kill switch check",
    )

    interval_min = max(1, int(config.MONITORING.regime_eval_interval_minutes))
    scheduler.add_job(
        regime_evaluate_stub,
        IntervalTrigger(minutes=interval_min),
        id="regime_evaluate_stub",
        name="Regime evaluation (stub)",
    )

    scheduler.add_job(
        begin_eod_monitoring,
        CronTrigger(hour=15, minute=30, timezone=ET),
        id="eod_monitoring",
        name="EOD monitoring",
    )

    scheduler.add_job(
        force_close_all,
        CronTrigger(hour=15, minute=45, timezone=ET),
        id="eod_force",
        name="EOD force close",
    )

    scheduler.add_job(
        daily_report,
        CronTrigger(hour=16, minute=15, timezone=ET),
        id="daily_report",
        name="Daily P&L report",
    )

    return scheduler


# ------------------------------------------------------------------
# Entry point
# ------------------------------------------------------------------


def main() -> None:
    """Start the trading bot scheduler."""
    setup_logging()
    logger.info("=" * 60)
    logger.info("Trading bot (market-regime scaffold) — Mode: %s", config.MODE)
    logger.info("Universe: %s", config.WATCHLIST)
    logger.info(
        "Capital (model): $%s | Max single position: %.0f%% | Max daily trades: %d",
        config.CAPITAL_USD,
        config.RISK.max_single_position * 100,
        config.MAX_TRADES_PER_DAY,
    )
    logger.info("Regime eval interval: %d min", config.MONITORING.regime_eval_interval_minutes)
    logger.info("=" * 60)

    try:
        notifier.notify_bot_started(
            mode=config.MODE,
            watchlist=list(config.WATCHLIST),
            bot_log_basename=os.path.basename(_bot_log_path()),
            assessment_log_basename=os.path.basename(_assessment_log_path()),
        )
    except Exception:
        logger.exception("Failed to send startup Discord notification")

    scheduler = create_scheduler()
    scheduler.start()
    logger.info("Scheduler started — jobs registered:")
    for job in scheduler.get_jobs():
        logger.info("  %s: %s", job.name, job.trigger)

    def shutdown(signum: Optional[int], frame: object) -> None:
        global _shutdown_notified
        logger.info("Shutdown signal received — cleaning up")
        if not _shutdown_notified:
            _shutdown_notified = True
            try:
                notifier.notify_bot_stopped(_shutdown_reason(signum))
            except Exception:
                logger.exception("Failed to send shutdown Discord notification")
        scheduler.shutdown(wait=False)
        try:
            executor.close_all_positions()
        except Exception:
            pass
        logger.info("Bot stopped")
        sys.exit(0)

    signal.signal(signal.SIGINT, shutdown)
    signal.signal(signal.SIGTERM, shutdown)

    try:
        while True:
            signal.pause()
    except (KeyboardInterrupt, SystemExit):
        shutdown(None, None)


if __name__ == "__main__":
    main()
