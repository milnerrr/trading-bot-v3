"""Discord webhook alerts — rich embeds for trade events, kill switches, and EOD summaries."""

import logging
from typing import List, Optional

from discord_webhook import DiscordEmbed, DiscordWebhook

import config

logger = logging.getLogger(__name__)


class Notifier:
    """Sends formatted Discord alerts for all trading events."""

    def __init__(self, webhook_url: Optional[str] = None) -> None:
        self.webhook_url = webhook_url or config.DISCORD_URL
        if not self.webhook_url:
            logger.warning("DISCORD_WEBHOOK_URL not set — notifications disabled")

    def _send(self, embed: DiscordEmbed) -> None:
        """Send an embed to Discord. Fails gracefully."""
        if not self.webhook_url:
            return
        try:
            webhook = DiscordWebhook(url=self.webhook_url)
            webhook.add_embed(embed)
            response = webhook.execute()
            if response and hasattr(response, "status_code"):
                if response.status_code not in (200, 204):
                    logger.warning("Discord returned status %s", response.status_code)
        except Exception as e:
            logger.error("Discord notification failed: %s", e)

    def notify_entry(
        self,
        symbol: str,
        side: str,
        entry: float,
        stop: float,
        target: float,
        entries_remaining_today: int,
    ) -> None:
        """Alert on new position opened."""
        embed = DiscordEmbed(
            title=f"{'🟢' if side == 'long' else '🔴'} New {side.upper()} — {symbol}",
            color="03b2f8" if side == "long" else "e74c3c",
        )
        embed.add_embed_field(name="Entry", value=f"${entry:.2f}", inline=True)
        embed.add_embed_field(name="Stop", value=f"${stop:.2f}", inline=True)
        embed.add_embed_field(name="Target", value=f"${target:.2f}", inline=True)
        embed.add_embed_field(name="Slots left today", value=str(entries_remaining_today), inline=True)
        embed.set_footer(text=f"Mode: {config.MODE}")
        embed.set_timestamp()
        self._send(embed)
        logger.info("Notified entry: %s %s @ %.2f", side, symbol, entry)

    def notify_assessment(
        self,
        symbol: str,
        sentiment: float,
        long_count: int,
        short_count: int,
        confluence_required: int,
        decision: str,
        reason: str,
        direction: Optional[str] = None,
        confidence: int = 0,
        close: Optional[float] = None,
        rsi: Optional[float] = None,
        confluence_total_slots: Optional[int] = None,
    ) -> None:
        """Legacy assessment hook (optional; regime logic may use structured logs instead)."""
        normalized_decision = decision.lower()
        decision_color = "2ecc71" if normalized_decision == "buy" else "f1c40f"
        decision_emoji = "🟢" if normalized_decision == "buy" else "🟡"
        embed = DiscordEmbed(
            title=f"{decision_emoji} Assessment — {symbol}",
            color=decision_color,
        )
        embed.add_embed_field(name="Decision", value=normalized_decision.upper(), inline=True)
        embed.add_embed_field(name="Direction", value=(direction or "none").upper(), inline=True)
        slots = confluence_total_slots if confluence_total_slots is not None else confluence_required
        embed.add_embed_field(name="Confluence", value=f"{confidence}/{confluence_required}", inline=True)
        embed.add_embed_field(name="Long Signals", value=f"{long_count}/{slots}", inline=True)
        embed.add_embed_field(name="Short Signals", value=f"{short_count}/{slots}", inline=True)
        embed.add_embed_field(name="Sentiment", value=f"{sentiment:.2f}", inline=True)
        if close is not None:
            embed.add_embed_field(name="Price", value=f"${close:.2f}", inline=True)
        if rsi is not None:
            embed.add_embed_field(name="RSI", value=f"{rsi:.1f}", inline=True)
        embed.add_embed_field(name="Reason", value=reason, inline=False)
        embed.set_footer(text=f"Mode: {config.MODE}")
        embed.set_timestamp()
        self._send(embed)
        logger.info(
            "Notified assessment: %s decision=%s direction=%s confluence=%d/%d reason=%s",
            symbol, normalized_decision, direction or "none", confidence, confluence_required, reason,
        )

    def notify_active_symbols(
        self,
        active: List[str],
        watchlist: List[str],
        *,
        scan_label: str = "Pre-market scan",
    ) -> None:
        """Discord alert listing symbols in the configured universe."""
        embed = DiscordEmbed(
            title=f"📋 {scan_label}",
            description=(
                "Configured tradable universe (market-regime strategy). "
                "Regime evaluation cadence is set in config.MONITORING.regime_eval_interval_minutes."
            ),
            color="3498db",
        )
        eval_str = ", ".join(active) if active else "*Empty — check config.BROKER.symbols / WATCHLIST.*"
        watch_str = ", ".join(watchlist) if watchlist else "(empty)"
        embed.add_embed_field(name="Universe", value=eval_str, inline=False)
        embed.add_embed_field(name="Configured list", value=watch_str, inline=False)
        embed.add_embed_field(name="Symbol count", value=str(len(active)), inline=True)
        embed.set_footer(text=f"Mode: {config.MODE} | Timeframe: {config.BROKER.timeframe}")
        embed.set_timestamp()
        self._send(embed)
        logger.info(
            "Notified evaluation universe (%s): %s",
            scan_label, active if active else "[]",
        )

    def notify_market_open(
        self,
        mode: str,
        capital_usd: int,
        entries_remaining_today: int,
        max_entries_per_day: int,
    ) -> None:
        """Discord alert when the regular session opens (09:30 ET)."""
        embed = DiscordEmbed(
            title="🔔 US market open",
            description="Regular session started — regime evaluation runs on its schedule.",
            color="2ecc71",
        )
        embed.add_embed_field(name="Mode", value=mode.upper(), inline=True)
        embed.add_embed_field(name="Capital (model)", value=f"${capital_usd:,}", inline=True)
        embed.add_embed_field(
            name="Entry slots today",
            value=f"{entries_remaining_today} / {max_entries_per_day} left",
            inline=True,
        )
        embed.set_footer(text="Market-regime scaffold (HMM wiring pending)")
        embed.set_timestamp()
        self._send(embed)
        logger.info("Notified market open (Discord)")

    def notify_bot_started(
        self,
        *,
        mode: str,
        watchlist: List[str],
        bot_log_basename: str,
        assessment_log_basename: str,
    ) -> None:
        """Alert when the bot process starts (new session log files)."""
        wl = ", ".join(watchlist) if watchlist else "(empty)"
        embed = DiscordEmbed(
            title="Bot started",
            description="Trading bot process is running with a new session log file pair.",
            color="3498db",
        )
        embed.add_embed_field(name="Mode", value=mode.upper(), inline=True)
        embed.add_embed_field(name="Symbols", value=str(len(watchlist)), inline=True)
        embed.add_embed_field(name="Watchlist", value=wl[:1020] or "(empty)", inline=False)
        embed.add_embed_field(
            name="Session logs",
            value=f"`{bot_log_basename}` / `{assessment_log_basename}`",
            inline=False,
        )
        embed.set_timestamp()
        self._send(embed)
        logger.info("Notified bot started (Discord)")

    def notify_bot_stopped(self, reason: str) -> None:
        """Alert on graceful shutdown (SIGINT/SIGTERM or manual stop)."""
        embed = DiscordEmbed(
            title="Bot stopped",
            description=f"Shutdown reason: **{reason}**",
            color="95a5a6",
        )
        embed.set_timestamp()
        self._send(embed)
        logger.info("Notified bot stopped (Discord): %s", reason)

    def notify_exit(self, symbol: str, pnl: float, reason: str) -> None:
        """Alert on position closed."""
        color = "2ecc71" if pnl >= 0 else "e74c3c"
        pnl_str = f"+${pnl:.2f}" if pnl >= 0 else f"-${abs(pnl):.2f}"
        embed = DiscordEmbed(
            title=f"{'✅' if pnl >= 0 else '❌'} Closed — {symbol}",
            color=color,
        )
        embed.add_embed_field(name="P&L", value=pnl_str, inline=True)
        embed.add_embed_field(name="Reason", value=reason, inline=True)
        embed.set_timestamp()
        self._send(embed)
        logger.info("Notified exit: %s pnl=%.2f reason=%s", symbol, pnl, reason)

    def notify_kill_switch(self, reason: str, day_pnl: float) -> None:
        """Alert when a kill switch is triggered."""
        embed = DiscordEmbed(
            title="⚠️ Kill Switch Triggered",
            description=reason,
            color="e67e22",
        )
        pnl_str = f"+${day_pnl:.2f}" if day_pnl >= 0 else f"-${abs(day_pnl):.2f}"
        embed.add_embed_field(name="Day P&L", value=pnl_str, inline=True)
        embed.set_timestamp()
        self._send(embed)
        logger.warning("Kill switch: %s | day_pnl=%.2f", reason, day_pnl)

    def notify_circuit_breaker(
        self,
        breaker_type: str,
        drawdown: float,
        equity: float,
        positions_closed: int,
        hmm_regime: str,
        action: str,
    ) -> None:
        """Alert on risk circuit breaker trigger events."""
        color = "f39c12" if action == "reduce_size" else "e74c3c"
        emoji = "⚠️" if action == "reduce_size" else "🛑"
        embed = DiscordEmbed(
            title=f"{emoji} Circuit Breaker — {breaker_type}",
            description=f"Action: **{action}**",
            color=color,
        )
        embed.add_embed_field(name="Drawdown", value=f"{drawdown:.2%}", inline=True)
        embed.add_embed_field(name="Equity", value=f"${equity:,.2f}", inline=True)
        embed.add_embed_field(name="Positions closed", value=str(positions_closed), inline=True)
        embed.add_embed_field(name="HMM regime", value=hmm_regime or "unknown", inline=True)
        embed.set_timestamp()
        self._send(embed)
        logger.warning(
            "Circuit breaker notified: %s dd=%.4f equity=%.2f closed=%d regime=%s action=%s",
            breaker_type,
            drawdown,
            equity,
            positions_closed,
            hmm_regime,
            action,
        )

    def notify_eod_summary(
        self,
        trades: int,
        wins: int,
        losses: int,
        total_pnl: float,
        win_rate: float,
        day_trades_opened: int,
    ) -> None:
        """End-of-day summary embed."""
        color = "2ecc71" if total_pnl >= 0 else "e74c3c"
        pnl_str = f"+${total_pnl:.2f}" if total_pnl >= 0 else f"-${abs(total_pnl):.2f}"
        embed = DiscordEmbed(
            title="📊 End of Day Summary",
            color=color,
        )
        embed.add_embed_field(name="Trades", value=str(trades), inline=True)
        embed.add_embed_field(name="Wins", value=str(wins), inline=True)
        embed.add_embed_field(name="Losses", value=str(losses), inline=True)
        embed.add_embed_field(name="Total P&L", value=pnl_str, inline=True)
        embed.add_embed_field(name="Win Rate", value=f"{win_rate:.0%}", inline=True)
        embed.add_embed_field(name="Same-day opens (journal)", value=str(day_trades_opened), inline=True)
        embed.set_footer(text=f"Capital (model): ${config.CAPITAL_USD:,} | Mode: {config.MODE}")
        embed.set_timestamp()
        self._send(embed)
        logger.info(
            "EOD summary sent: trades=%d pnl=%.2f win_rate=%.2f",
            trades, total_pnl, win_rate,
        )
