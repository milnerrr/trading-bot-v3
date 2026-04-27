"""State tracking, EOD close, kill switch layers, PDT rolling counter."""

import logging
from datetime import datetime, timedelta
from typing import Any, Dict, Optional

import config
from logger import TradeLogger
from notifier import Notifier
from order_executor import OrderExecutor

logger = logging.getLogger(__name__)


class PositionManager:
    """Manages local position state, kill switches, PDT counter, and EOD close."""

    def __init__(
        self,
        trade_logger: Optional[TradeLogger] = None,
        notifier: Optional[Notifier] = None,
        executor: Optional[OrderExecutor] = None,
    ) -> None:
        self.positions: Dict[str, Dict[str, Any]] = {}
        self.trade_logger = trade_logger or TradeLogger()
        self.notifier = notifier or Notifier()
        self.executor = executor or OrderExecutor()
        self._halt_trading = False
        self._cooldown_until: Optional[datetime] = None
        self._eod_no_new_entries = False

    # ------------------------------------------------------------------
    # Position state
    # ------------------------------------------------------------------

    def sync(self) -> None:
        """Reconcile local state with Alpaca API positions.

        Called every 60 seconds. Detects fills and exits to update the trade journal.
        """
        try:
            api_positions = self.executor.get_positions()
            api_symbols = set()

            for pos in api_positions:
                symbol = pos.symbol
                api_symbols.add(symbol)
                qty = abs(float(pos.qty))
                side = "long" if float(pos.qty) > 0 else "short"
                entry_price = float(pos.avg_entry_price)
                unrealized_pnl = float(pos.unrealized_pl)

                if symbol not in self.positions:
                    # New position detected from API (e.g. filled while we weren't tracking)
                    self.positions[symbol] = {
                        "qty": qty,
                        "entry_price": entry_price,
                        "side": side,
                        "unrealized_pnl": unrealized_pnl,
                    }
                    logger.info("Synced new position: %s %s %.0f @ %.2f", side, symbol, qty, entry_price)
                else:
                    self.positions[symbol]["unrealized_pnl"] = unrealized_pnl

            # Detect closed positions (in local state but not in API)
            closed = [s for s in self.positions if s not in api_symbols]
            for symbol in closed:
                pos_data = self.positions.pop(symbol)
                logger.info("Position closed (detected via sync): %s", symbol)
                # Try to update the trade journal
                open_trade = self.trade_logger.get_open_trade_by_symbol(symbol)
                if open_trade:
                    pnl = pos_data.get("unrealized_pnl", 0.0)
                    self.trade_logger.log_exit(
                        trade_id=open_trade["id"],
                        exit_price=0.0,  # exact price unknown from sync
                        pnl=pnl,
                        is_day_trade=True,
                        status="closed",
                    )
                    self.notifier.notify_exit(symbol, pnl, "bracket/sync")

            logger.debug("Sync complete: %d active positions", len(self.positions))
        except Exception as e:
            logger.error("Position sync failed: %s", e)

    def is_flat(self) -> bool:
        """True if no open positions."""
        return len(self.positions) == 0

    def has_position(self, symbol: str) -> bool:
        """Check if we already hold a position in the given symbol."""
        return symbol in self.positions

    def add_position(
        self,
        symbol: str,
        qty: float,
        entry_price: float,
        side: str,
        stop: float,
        target: float,
        trigger_signals: str = "",
        sentiment_score: float = 0.0,
    ) -> Optional[int]:
        """Record a new position locally and in the trade journal.

        Returns the trade_id from the journal.
        """
        self.positions[symbol] = {
            "qty": qty,
            "entry_price": entry_price,
            "side": side,
            "stop": stop,
            "target": target,
        }
        trade_id = self.trade_logger.log_entry(
            symbol=symbol,
            entry_price=entry_price,
            qty=qty,
            side=side,
            stop=stop,
            target=target,
            trigger_signals=trigger_signals,
            sentiment_score=sentiment_score,
        )
        return trade_id

    # ------------------------------------------------------------------
    # PDT counter
    # ------------------------------------------------------------------

    def pdt_trades_remaining(self) -> int:
        """Count day trades in last 5 business days, return remaining allowance."""
        day_trades = self.trade_logger.get_day_trades_rolling_5_days()
        used = len(day_trades)
        remaining = max(config.MAX_DAY_TRADES_ROLLING_5_DAYS - used, 0)
        logger.debug("PDT: %d used, %d remaining", used, remaining)
        return remaining

    def record_day_trade(self) -> None:
        """Called when a same-day open+close completes. Checks PDT limit."""
        remaining = self.pdt_trades_remaining()
        if remaining <= 0:
            next_date = self._next_pdt_available_date()
            self.notifier.notify_pdt_limit(next_date)
            logger.warning("PDT limit reached — no new entries until %s", next_date)

    def _next_pdt_available_date(self) -> str:
        """Estimate when the oldest rolling day trade expires (5 business days from it)."""
        day_trades = self.trade_logger.get_day_trades_rolling_5_days()
        if not day_trades:
            return "now"
        # Oldest trade in the rolling window
        oldest_time = min(t["entry_time"] for t in day_trades)
        oldest_dt = datetime.fromisoformat(oldest_time)
        # Add ~6 calendar days to cover 5 business days
        available = oldest_dt + timedelta(days=6)
        return available.strftime("%Y-%m-%d")

    # ------------------------------------------------------------------
    # Kill switches
    # ------------------------------------------------------------------

    def get_day_pnl(self) -> float:
        """Return today's realized P&L."""
        return self.trade_logger.get_daily_pnl()

    def _check_daily_loss_limit(self) -> bool:
        """True if daily loss limit is breached."""
        day_pnl = self.get_day_pnl()
        limit = -(config.CAPITAL_USD * config.MAX_DAILY_LOSS_PCT)
        if day_pnl <= limit:
            logger.warning("Daily loss limit hit: $%.2f <= $%.2f", day_pnl, limit)
            return True
        return False

    def _check_consecutive_losses(self) -> bool:
        """True if consecutive loss limit is reached (triggers cooldown)."""
        count = self.trade_logger.get_consecutive_losses()
        if count >= config.CONSECUTIVE_LOSS_LIMIT:
            logger.warning("Consecutive losses: %d >= %d", count, config.CONSECUTIVE_LOSS_LIMIT)
            return True
        return False

    def _check_max_trades_today(self) -> bool:
        """True if max entries per day has been reached."""
        trades_today = self.trade_logger.get_trades_today()
        # Count entries opened today regardless of current status (open/closed/eod_close),
        # so an open trade immediately consumes one daily trade slot.
        if len(trades_today) >= config.MAX_TRADES_PER_DAY:
            logger.info("Max trades today reached: %d", len(trades_today))
            return True
        return False

    def _is_in_cooldown(self) -> bool:
        """True if currently in a consecutive-loss cooldown period."""
        if self._cooldown_until and datetime.utcnow() < self._cooldown_until:
            logger.info("In cooldown until %s", self._cooldown_until.isoformat())
            return True
        return False

    def can_trade(self) -> bool:
        """Master check — returns True only if all kill switch layers pass.

        Layers checked:
        1. Manual halt flag
        2. EOD no-new-entries flag
        3. Daily loss limit
        4. Consecutive loss cooldown
        5. PDT guard
        6. Max trades today
        """
        if self._halt_trading:
            logger.info("Trading halted (manual/kill switch)")
            return False

        if self._eod_no_new_entries:
            logger.info("EOD — no new entries")
            return False

        # Daily loss limit
        if self._check_daily_loss_limit():
            day_pnl = self.get_day_pnl()
            self._halt_trading = True
            self.notifier.notify_kill_switch(
                "Daily loss limit breached", day_pnl
            )
            # Close all positions
            self.executor.close_all_positions()
            return False

        # Consecutive losses -> 30min cooldown
        if self._check_consecutive_losses():
            if not self._is_in_cooldown():
                self._cooldown_until = datetime.utcnow() + timedelta(minutes=30)
                day_pnl = self.get_day_pnl()
                self.notifier.notify_kill_switch(
                    f"{config.CONSECUTIVE_LOSS_LIMIT} consecutive losses — 30min cooldown",
                    day_pnl,
                )
            return False

        if self._is_in_cooldown():
            return False

        # PDT guard — hard stop
        if self.pdt_trades_remaining() <= 0:
            logger.warning("PDT guard: 0 trades remaining")
            return False

        # Max trades today
        if self._check_max_trades_today():
            return False

        return True

    # ------------------------------------------------------------------
    # EOD close
    # ------------------------------------------------------------------

    def begin_eod_monitoring(self) -> None:
        """Called at 3:30pm ET — blocks new entries."""
        self._eod_no_new_entries = True
        logger.info("EOD monitoring started — no new entries")

    def force_close_all(self) -> None:
        """Called at 3:45pm ET — close everything regardless of state."""
        logger.info("EOD force close — closing all positions and cancelling orders")
        self.executor.cancel_all_orders()
        self.executor.close_all_positions()
        # Mark all local positions as closed
        for symbol in list(self.positions.keys()):
            open_trade = self.trade_logger.get_open_trade_by_symbol(symbol)
            if open_trade:
                self.trade_logger.log_exit(
                    trade_id=open_trade["id"],
                    exit_price=0.0,
                    pnl=self.positions[symbol].get("unrealized_pnl", 0.0),
                    is_day_trade=True,
                    status="eod_close",
                )
        self.positions.clear()
        logger.info("EOD force close complete")

    def generate_eod_report(self) -> None:
        """Generate and send the end-of-day summary to Discord."""
        summary = self.trade_logger.get_trades_summary_today()
        self.notifier.notify_eod_summary(
            trades=summary["trades"],
            wins=summary["wins"],
            losses=summary["losses"],
            total_pnl=summary["total_pnl"],
            win_rate=summary["win_rate"],
            pdt_used=summary["pdt_used"],
        )
        logger.info("EOD report sent: %s", summary)

    def reset_daily_state(self) -> None:
        """Reset daily flags for a new trading session."""
        self._halt_trading = False
        self._cooldown_until = None
        self._eod_no_new_entries = False
        self.positions.clear()
        logger.info("Daily state reset")
