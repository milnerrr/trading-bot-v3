"""Tests for DiscordNotifier. No real webhook calls."""

from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from src.utils.notifier import DiscordNotifier


@pytest.fixture
def notifier():
    return DiscordNotifier(webhook_url="https://discord.com/api/webhooks/test/test", enabled=True)


@pytest.fixture
def disabled_notifier():
    return DiscordNotifier(webhook_url="https://discord.com/api/webhooks/test/test", enabled=False)


@pytest.mark.asyncio
async def test_notify_sends_post_when_enabled(notifier):
    with patch("aiohttp.ClientSession.post", new_callable=AsyncMock) as mock_post:
        mock_post.return_value.__aenter__ = AsyncMock(return_value=MagicMock(status=204))
        mock_post.return_value.__aexit__ = AsyncMock(return_value=False)
        await notifier.notify("test_event", "Test Title", {"Field": "Value"}, colour=0x2ECC71)
        mock_post.assert_called_once()


@pytest.mark.asyncio
async def test_disabled_notifier_does_not_call_webhook(disabled_notifier):
    with patch("aiohttp.ClientSession.post", new_callable=AsyncMock) as mock_post:
        await disabled_notifier.notify("test_event", "Title", {})
        mock_post.assert_not_called()


@pytest.mark.asyncio
async def test_session_start_notification_sends(notifier):
    with patch.object(notifier, "notify", new_callable=AsyncMock) as mock_notify:
        await notifier.session_start(20000.0, 80000.0, 610.0, 590.0, 18.4, "NORMAL")
        mock_notify.assert_called_once()
        assert mock_notify.call_args[0][0] == "session_start"


@pytest.mark.asyncio
async def test_position_closed_profit_uses_green(notifier):
    with patch.object(notifier, "notify", new_callable=AsyncMock) as mock_notify:
        await notifier.position_closed("SPY", "long", 598.0, 602.0, 50, 200.0, 0.67, "vwap_exit")
        assert mock_notify.call_args.kwargs["colour"] == 0x2ECC71


@pytest.mark.asyncio
async def test_position_closed_loss_uses_red(notifier):
    with patch.object(notifier, "notify", new_callable=AsyncMock) as mock_notify:
        await notifier.position_closed("SPY", "long", 598.0, 594.0, 50, -200.0, -0.67, "boundary_stop")
        assert mock_notify.call_args.kwargs["colour"] == 0xE74C3C


@pytest.mark.asyncio
async def test_daily_loss_halt_notification(notifier):
    with patch.object(notifier, "notify", new_callable=AsyncMock) as mock_notify:
        await notifier.daily_loss_halt(-410.0, -400.0, 20000.0)
        assert "daily_loss_halt" in str(mock_notify.call_args)


@pytest.mark.asyncio
async def test_webhook_failure_does_not_raise(notifier):
    with patch("aiohttp.ClientSession.post", side_effect=Exception("Network error")):
        try:
            await notifier.notify("test_event", "Title", {})
        except Exception:
            pytest.fail("DiscordNotifier raised an exception on webhook failure")


@pytest.mark.asyncio
async def test_vix_emergency_notification(notifier):
    with patch.object(notifier, "notify", new_callable=AsyncMock) as mock_notify:
        await notifier.vix_emergency(65.0, 60.0)
        assert "vix_emergency" in str(mock_notify.call_args)


@pytest.mark.asyncio
async def test_regime_change_notification(notifier):
    with patch.object(notifier, "notify", new_callable=AsyncMock) as mock_notify:
        await notifier.regime_change(41.0, "ELEVATED", "EXTREME")
        mock_notify.assert_called_once()

