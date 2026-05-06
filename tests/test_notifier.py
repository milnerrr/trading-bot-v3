"""Tests for notifier.py — Discord message formatting (mock webhook)."""

from unittest.mock import MagicMock, patch

import pytest

import config
from notifier import Notifier


@pytest.fixture
def notifier():
    """Create a Notifier using DISCORD_WEBHOOK_URL from .env when set."""
    url = config.DISCORD_URL or "https://discord.com/api/webhooks/test/fake"
    return Notifier(webhook_url=url)


def test_notify_entry(notifier):
    """notify_entry should construct and send an embed without crashing."""
    with patch("notifier.DiscordWebhook") as MockWebhook:
        mock_instance = MockWebhook.return_value
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_instance.execute.return_value = mock_response

        notifier.notify_entry(
            symbol="TSLA", side="long", entry=250.0,
            stop=245.0, target=257.5, pdt_remaining=2,
        )

        MockWebhook.assert_called_once()
        mock_instance.add_embed.assert_called_once()
        mock_instance.execute.assert_called_once()


def test_notify_exit_profit(notifier):
    """notify_exit with positive P&L."""
    with patch("notifier.DiscordWebhook") as MockWebhook:
        mock_instance = MockWebhook.return_value
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_instance.execute.return_value = mock_response

        notifier.notify_exit(symbol="TSLA", pnl=50.0, reason="target")
        mock_instance.add_embed.assert_called_once()


def test_notify_exit_loss(notifier):
    """notify_exit with negative P&L."""
    with patch("notifier.DiscordWebhook") as MockWebhook:
        mock_instance = MockWebhook.return_value
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_instance.execute.return_value = mock_response

        notifier.notify_exit(symbol="NVDA", pnl=-20.0, reason="stop")
        mock_instance.add_embed.assert_called_once()


def test_notify_kill_switch(notifier):
    """notify_kill_switch should send an orange warning embed."""
    with patch("notifier.DiscordWebhook") as MockWebhook:
        mock_instance = MockWebhook.return_value
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_instance.execute.return_value = mock_response

        notifier.notify_kill_switch(reason="Daily loss limit", day_pnl=-96.0)
        mock_instance.add_embed.assert_called_once()


def test_notify_pdt_limit(notifier):
    """notify_pdt_limit should send a red embed."""
    with patch("notifier.DiscordWebhook") as MockWebhook:
        mock_instance = MockWebhook.return_value
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_instance.execute.return_value = mock_response

        notifier.notify_pdt_limit(next_available_date="2026-03-29")
        mock_instance.add_embed.assert_called_once()


def test_notify_eod_summary(notifier):
    """notify_eod_summary should send a summary embed."""
    with patch("notifier.DiscordWebhook") as MockWebhook:
        mock_instance = MockWebhook.return_value
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_instance.execute.return_value = mock_response

        notifier.notify_eod_summary(
            trades=5, wins=3, losses=2,
            total_pnl=120.0, win_rate=0.6, pdt_used=2,
        )
        mock_instance.add_embed.assert_called_once()


def test_notify_assessment(notifier):
    """notify_assessment should send a structured assessment embed."""
    with patch("notifier.DiscordWebhook") as MockWebhook:
        mock_instance = MockWebhook.return_value
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_instance.execute.return_value = mock_response

        notifier.notify_assessment(
            symbol="TSLA",
            sentiment=0.71,
            long_count=4,
            short_count=1,
            confluence_required=3,
            decision="buy",
            reason="Confluence met and order submitted",
            direction="long",
            confidence=4,
            close=251.22,
            rsi=62.4,
        )
        mock_instance.add_embed.assert_called_once()


def test_no_webhook_url():
    """Should not crash when webhook URL is not set."""
    n = Notifier(webhook_url=None)
    # These should all be no-ops, not errors
    n.notify_entry("TSLA", "long", 250.0, 245.0, 257.5, 2)
    n.notify_exit("TSLA", 50.0, "target")
    n.notify_kill_switch("test", -50.0)
    n.notify_pdt_limit("2026-03-29")
    n.notify_eod_summary(0, 0, 0, 0.0, 0.0, 0)
    n.notify_assessment(
        symbol="TSLA",
        sentiment=0.5,
        long_count=2,
        short_count=2,
        confluence_required=3,
        decision="skip",
        reason="No confluence reached",
    )
    n.notify_active_symbols([], ["TSLA", "NVDA"])
    n.notify_market_open(mode="paper", capital_usd=1000, pdt_remaining=3)
    n.notify_bot_started(
        mode="paper",
        watchlist=["TSLA"],
        bot_log_basename="bot_test.log",
        assessment_log_basename="assessments_test.log",
    )
    n.notify_bot_stopped("SIGINT")


def test_notify_active_symbols(notifier):
    """notify_active_symbols should send an embed with active list and watchlist."""
    with patch("notifier.DiscordWebhook") as MockWebhook:
        mock_instance = MockWebhook.return_value
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_instance.execute.return_value = mock_response

        notifier.notify_active_symbols(
            ["TSLA", "NVDA"],
            ["TSLA", "NVDA", "AMD"],
            scan_label="Pre-market scan (08:00 ET)",
        )
        mock_instance.add_embed.assert_called_once()


def test_notify_market_open(notifier):
    """notify_market_open should send a green session embed."""
    with patch("notifier.DiscordWebhook") as MockWebhook:
        mock_instance = MockWebhook.return_value
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_instance.execute.return_value = mock_response

        notifier.notify_market_open(mode="paper", capital_usd=1000, pdt_remaining=2)
        mock_instance.add_embed.assert_called_once()


def test_notify_bot_started(notifier):
    """notify_bot_started should send session lifecycle embed with log basenames."""
    with patch("notifier.DiscordWebhook") as MockWebhook:
        mock_instance = MockWebhook.return_value
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_instance.execute.return_value = mock_response

        notifier.notify_bot_started(
            mode="paper",
            watchlist=["TSLA", "NVDA"],
            bot_log_basename="bot_20260505_120000.log",
            assessment_log_basename="assessments_20260505_120000.log",
        )
        mock_instance.add_embed.assert_called_once()


def test_notify_bot_stopped(notifier):
    """notify_bot_stopped should send shutdown reason embed."""
    with patch("notifier.DiscordWebhook") as MockWebhook:
        mock_instance = MockWebhook.return_value
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_instance.execute.return_value = mock_response

        notifier.notify_bot_stopped("SIGTERM")
        mock_instance.add_embed.assert_called_once()


def test_discord_failure_graceful(notifier):
    """Should not crash when Discord returns an error."""
    with patch("notifier.DiscordWebhook") as MockWebhook:
        mock_instance = MockWebhook.return_value
        mock_instance.execute.side_effect = Exception("Connection refused")

        # Should log error but not raise
        notifier.notify_entry("TSLA", "long", 250.0, 245.0, 257.5, 2)


@pytest.mark.skipif(
    not config.DISCORD_URL,
    reason="DISCORD_WEBHOOK_URL not set (copy .env.example to .env and fill in)",
)
def test_live_discord_webhook_from_env():
    """Sends one real embed to the webhook from .env (no mock)."""
    n = Notifier(webhook_url=config.DISCORD_URL)
    n.notify_exit(symbol="TEST-BOT", pnl=0.0, reason="pytest: live Discord webhook check")
