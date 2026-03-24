"""Tests for notifier.py — Discord message formatting (mock webhook)."""

from unittest.mock import MagicMock, patch

import pytest

from notifier import Notifier


@pytest.fixture
def notifier():
    """Create a Notifier with a fake webhook URL."""
    return Notifier(webhook_url="https://discord.com/api/webhooks/test/fake")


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


def test_no_webhook_url():
    """Should not crash when webhook URL is not set."""
    n = Notifier(webhook_url=None)
    # These should all be no-ops, not errors
    n.notify_entry("TSLA", "long", 250.0, 245.0, 257.5, 2)
    n.notify_exit("TSLA", 50.0, "target")
    n.notify_kill_switch("test", -50.0)
    n.notify_pdt_limit("2026-03-29")
    n.notify_eod_summary(0, 0, 0, 0.0, 0.0, 0)


def test_discord_failure_graceful(notifier):
    """Should not crash when Discord returns an error."""
    with patch("notifier.DiscordWebhook") as MockWebhook:
        mock_instance = MockWebhook.return_value
        mock_instance.execute.side_effect = Exception("Connection refused")

        # Should log error but not raise
        notifier.notify_entry("TSLA", "long", 250.0, 245.0, 257.5, 2)
