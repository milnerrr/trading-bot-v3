"""Entry point / APScheduler loop for the AI trading bot.

Schedule (all times ET):
    08:00  Pre-market — reset daily state; Discord shows full WATCHLIST for the session
    09:30  Market open — start trading loop
    Every 60s  Sync positions, check kill switches
    Every 5min  Rank full watchlist; enter at most one best flat candidate
    Every 1min  Re-score watchlist; optional rotation out of weakening holds into stronger flat names
    15:30  Begin EOD monitoring — no new entries
    15:45  Force close all positions
    16:15  Generate and send daily P&L report to Discord
"""

import atexit
import logging
import os
import signal
import sys
import time
from datetime import datetime, timezone
from typing import Optional, Set, Tuple

import pandas as pd
import pytz
from apscheduler.schedulers.background import BackgroundScheduler
from apscheduler.triggers.cron import CronTrigger
from apscheduler.triggers.interval import IntervalTrigger

import config
from candidate_ranking import (
    collect_flat_candidates,
    composite_score,
    pick_best,
    score_symbol_signal,
)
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
from sentiment import SentimentAnalyzer, flush_article_sentiment_cache
from signal_engine import SignalEngine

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

_live_verbose_logged = 0
_shutdown_notified = False
_last_rotation_monotonic: float = 0.0


def _trigger_str(signal: dict, direction: str) -> str:
    trig = signal["long_signals" if direction == "long" else "short_signals"]
    return (
        f"vwap={trig['vwap']},ema={trig['ema_cross']},rsi={trig['rsi']},"
        f"vol={trig['volume']}"
        + (f",sent={trig['sentiment']}" if "sentiment" in trig else "")
        + (f",talib_adx={trig['talib_adx']}" if "talib_adx" in trig else "")
    )


def _shutdown_reason(signum: Optional[int]) -> str:
    """Human-readable reason for Discord/lifecycle logging."""
    if signum is None:
        return "KeyboardInterrupt / manual shutdown"
    try:
        return signal.Signals(signum).name
    except (ValueError, AttributeError):
        return f"signal {signum}"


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
atexit.register(flush_article_sentiment_cache)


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
    """Attach session assessments log handler if missing (e.g. manual evaluate_and_trade in a -c one-liner)."""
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
    logger.info("Pre-market: running signal evaluation (force=True)")
    evaluate_and_trade(force=True)


def market_open() -> None:
    """09:30 ET — Log market open."""
    logger.info("=== Market open — trading session started ===")
    slots = position_manager.entries_remaining_today()
    logger.info(
        "Mode: %s | Capital: $%s | Entry slots remaining today: %d / %d",
        config.MODE, config.CAPITAL_USD, slots, config.MAX_TRADES_PER_DAY,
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
        # can_trade() internally triggers kill switches and notifications
        can = position_manager.can_trade()
        logger.debug("Sync complete — can_trade=%s", can)
    except Exception as e:
        logger.error("Sync/check error: %s", e)


def try_enter_best_ranked_for_held_symbols(
    held: Set[str],
    *,
    force: bool,
    context: str,
) -> Tuple[bool, list]:
    """Rank flat names vs ``held``; enter top candidate if conviction floor clears.

    Returns:
        (entered, ranking_rows) ranking_rows is list of (symbol, composite, tie_break) for INFO logging.
    """
    if not force and not executor._is_market_open():
        logger.info("Market closed (Alpaca clock) — skipping %s entry sweep", context)
        return False, []

    candidates, skips = collect_flat_candidates(
        list(config.WATCHLIST),
        held,
        signal_engine,
        sentiment_analyzer,
        skip_symbols=None,
    )
    for symbol, reason in skips:
        if config.LIVE_VERBOSE_SIGNALS:
            if config.USE_SENTIMENT:
                sent = sentiment_analyzer.get_sentiment(symbol)
            else:
                sent = float(config.SENTIMENT_NEUTRAL_SCORE)
            df = signal_engine.fetch_bars(symbol, limit=100)
            sig = signal_engine.evaluate_signals(df, sent, symbol=symbol) if df is not None else None
            if sig is not None:
                _log_live_verbose_signal(symbol, sig)

        assessment_logger.info(
            "symbol=%s decision=SKIP reason=%s (ranking/%s)",
            symbol, reason, context,
        )

    qualified = [
        c for c in candidates
        if c.composite_score >= float(config.CONVICTION_SCORE_MIN)
    ]
    ranking_rows = [
        (c.symbol, round(c.composite_score, 4), round(c.tie_break_reward_usd, 2))
        for c in sorted(candidates, key=lambda x: (-x.composite_score, -x.tie_break_reward_usd))
    ]
    logger.info("%s ranking (flat): %s", context.capitalize(), ranking_rows or "(none)")

    best = pick_best(qualified)
    if best is None:
        assessment_logger.info(
            "portfolio decision=SKIP reason=no_ranked_candidate_above_floor_%s composite_min=%s (context=%s)",
            config.CONVICTION_SCORE_MIN, config.CONVICTION_SCORE_MIN, context,
        )
        return False, ranking_rows

    _log_live_verbose_signal(best.symbol, best.signal)

    if not position_manager.can_trade():
        assessment_logger.info(
            "symbol=%s decision=SKIP reason=blocked_by_kill_or_limits_after_rank_%s",
            best.symbol, context,
        )
        return False, ranking_rows

    direction = best.signal["direction"]
    assert direction is not None
    price = best.signal["close"]
    atr = best.signal["atr"]
    long_count = sum(best.signal["long_signals"].values())
    short_count = sum(best.signal["short_signals"].values())
    adx_log = best.signal.get("adx")
    adx_part = f"{float(adx_log):.2f}" if adx_log is not None else "n/a"

    logger.info(
        "[%s] Best: %s %s score=%.3f tier_pct=%.2f%% | conf=%d/%d | RSI=%.1f | sent=%.2f | ADX=%s",
        context, direction.upper(), best.symbol, best.composite_score,
        best.position_size_pct * 100,
        best.signal["confidence"], best.signal["confluence_total_slots"],
        best.signal["rsi"], best.sentiment, adx_part,
    )

    order = executor.submit_bracket_order(
        symbol=best.symbol,
        side=direction,
        price=float(price),
        atr=float(atr),
        confluence=int(best.signal["confidence"]),
        position_size_pct=float(best.position_size_pct),
    )
    if order is None:
        reason = executor.last_order_skip_reason or "Order submission failed"
        assessment_logger.info(
            "symbol=%s decision=SKIP reason=%s direction=%s score=%.3f (context=%s)",
            best.symbol, reason, direction, best.composite_score, context,
        )
        return False, ranking_rows

    position_manager.add_position(
        symbol=best.symbol,
        qty=order["qty"],
        entry_price=order["price"],
        side=direction,
        stop=order["stop"],
        target=order["target"],
        trigger_signals=_trigger_str(best.signal, direction),
        sentiment_score=best.sentiment,
        composite_score_entry=float(best.composite_score),
    )
    notifier.notify_entry(
        symbol=best.symbol,
        side=direction,
        entry=order["price"],
        stop=order["stop"],
        target=order["target"],
        entries_remaining_today=position_manager.entries_remaining_today(),
    )
    assessment_logger.info(
        "symbol=%s decision=BUY reason=top_rank_score=%.4f tier_pct=%.4f context=%s dir=%s conf=%d long=%d short=%d sent=%.2f close=%.2f rsi=%.1f",
        best.symbol,
        best.composite_score,
        best.position_size_pct,
        context,
        direction,
        best.signal["confidence"],
        long_count,
        short_count,
        best.sentiment,
        best.signal["close"],
        best.signal["rsi"],
    )
    return True, ranking_rows


def evaluate_and_trade(force: bool = False) -> None:
    """Every 5min — Rank full watchlist; enter at most one flat name.

    Args:
        force: When True, skip the Alpaca market-open gate (pre-market harness).
    """
    ensure_assessment_logging()
    if not config.WATCHLIST:
        logger.warning("config.WATCHLIST is empty — skipping evaluation")
        return

    if not force and not executor._is_market_open():
        logger.info("Market closed (Alpaca clock) — skipping signal evaluation")
        return

    if not position_manager.can_trade():
        logger.info("Cannot trade — kill switch or limit active")
        return

    held = set(position_manager.positions.keys())
    try_enter_best_ranked_for_held_symbols(held, force=force, context="5min")


def reassess_and_maybe_rotate() -> None:
    """Every 1min — Rotate from a weakening hold into a materially stronger flat name."""
    global _last_rotation_monotonic
    ensure_assessment_logging()
    if not config.WATCHLIST:
        return

    if not executor._is_market_open():
        return

    if time.monotonic() - _last_rotation_monotonic < float(config.ROTATION_COOLDOWN_SEC):
        return

    position_manager.sync()
    held_now = set(position_manager.positions.keys())
    if not held_now:
        return

    if not position_manager.can_trade():
        return

    flat_candidates, _ = collect_flat_candidates(
        list(config.WATCHLIST),
        held_now,
        signal_engine,
        sentiment_analyzer,
    )
    qualified_flat = [
        c for c in flat_candidates
        if c.composite_score >= float(config.CONVICTION_SCORE_MIN)
    ]
    best_flat = pick_best(qualified_flat)
    if best_flat is None:
        return
    if position_manager.has_position(best_flat.symbol):
        return

    held_scored: list[tuple[str, float, Optional[float]]] = []
    for sym in sorted(held_now):
        meta = position_manager.positions.get(sym, {})
        entry_sc = meta.get("composite_score_entry")
        sig, sentiment, reason = score_symbol_signal(sym, signal_engine, sentiment_analyzer)

        held_side = meta.get("side")
        score_now = 0.0
        if sig is None:
            logger.debug("[rotate] Held %s: no signal (%s)", sym, reason)
        elif held_side is not None and sig.get("direction") != held_side:
            score_now = 0.0
        else:
            score_now = float(composite_score(sym, sig, sentiment))

        if entry_sc is None:
            logger.debug("[rotate] Skipping rotation eval for %s — no composite_score_entry", sym)
            continue
        held_scored.append((sym, score_now, float(entry_sc)))

    held_scored.sort(key=lambda t: t[1])

    for sym_h, score_now, entry_sc in held_scored:
        weakening = score_now < float(entry_sc) * float(config.WEAKENING_SCORE_RATIO)
        edge = float(best_flat.composite_score) >= score_now * float(config.ROTATION_EDGE_MULT)
        if not (weakening and edge):
            continue

        logger.info(
            "[rotate] Exit %s (score_now=%.3f vs entry=%.3f) → consider %s (score=%.3f)",
            sym_h, score_now, entry_sc, best_flat.symbol, best_flat.composite_score,
        )
        closed = executor.close_position(sym_h)
        if not closed:
            assessment_logger.info(
                "symbol=%s decision=SKIP reason=close_failed_for_rotate",
                sym_h,
            )
            return

        _last_rotation_monotonic = time.monotonic()
        position_manager.sync()

        refreshed_held = set(position_manager.positions.keys())
        try_enter_best_ranked_for_held_symbols(
            refreshed_held,
            force=False,
            context="rotate",
        )
        return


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

    # Re-score every minute for opportunity rotation
    scheduler.add_job(reassess_and_maybe_rotate, IntervalTrigger(minutes=1),
                      id="reassess_rotate", name="Opportunity reassess & rotate")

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
    logger.info("Max entries/day: %d | Conviction floor: %.2f", config.MAX_TRADES_PER_DAY, config.CONVICTION_SCORE_MIN)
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

    # Graceful shutdown
    def shutdown(signum, frame):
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
            flush_article_sentiment_cache()
        except Exception:
            logger.exception("Failed to flush sentiment article cache")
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
