"""Rate-limited event notifier with optional email and webhook delivery."""

from __future__ import annotations

import logging
import os
import smtplib
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from email.message import EmailMessage
from typing import Any, Dict, Optional

import requests

from monitoring.logger import MonitoringContext, MonitoringLogger

logger = logging.getLogger(__name__)


@dataclass
class NotificationEvent:
    event_type: str
    title: str
    message: str
    payload: Dict[str, Any] = field(default_factory=dict)


class EventNotifier:
    """Delivers alerts to console/log/email/webhook with event-type rate limits."""

    def __init__(
        self,
        *,
        monitoring_logger: MonitoringLogger,
        webhook_url: Optional[str] = None,
        email_to: Optional[str] = None,
        email_from: Optional[str] = None,
        smtp_host: Optional[str] = None,
        smtp_port: int = 587,
        smtp_user: Optional[str] = None,
        smtp_password: Optional[str] = None,
        smtp_tls: bool = True,
        rate_limit_minutes: int = 15,
    ) -> None:
        self.monitoring_logger = monitoring_logger
        self.webhook_url = webhook_url or os.getenv("MONITORING_WEBHOOK_URL")
        self.email_to = email_to or os.getenv("MONITORING_EMAIL_TO")
        self.email_from = email_from or os.getenv("MONITORING_EMAIL_FROM")
        self.smtp_host = smtp_host or os.getenv("MONITORING_SMTP_HOST")
        self.smtp_port = int(smtp_port)
        self.smtp_user = smtp_user or os.getenv("MONITORING_SMTP_USER")
        self.smtp_password = smtp_password or os.getenv("MONITORING_SMTP_PASSWORD")
        self.smtp_tls = bool(smtp_tls)
        self.rate_limit = timedelta(minutes=int(rate_limit_minutes))
        self._last_sent: Dict[str, datetime] = {}

    def notify(self, event: NotificationEvent, ctx: MonitoringContext) -> bool:
        if not self._allowed(event.event_type):
            return False
        self._last_sent[event.event_type] = datetime.now(timezone.utc)

        console_msg = f"[{event.event_type}] {event.title}: {event.message}"
        print(console_msg)
        self.monitoring_logger.log_alert(console_msg, ctx, event_payload=event.payload)

        self._send_webhook(event)
        self._send_email(event)
        return True

    def notify_regime_change(self, from_regime: str, to_regime: str, ctx: MonitoringContext) -> bool:
        return self.notify(
            NotificationEvent(
                event_type="regime_change",
                title="Regime Changed",
                message=f"{from_regime} -> {to_regime}",
                payload={"from_regime": from_regime, "to_regime": to_regime},
            ),
            ctx,
        )

    def notify_circuit_breaker(self, breaker_type: str, drawdown: float, ctx: MonitoringContext) -> bool:
        return self.notify(
            NotificationEvent(
                event_type="circuit_breaker",
                title="Circuit Breaker Triggered",
                message=f"{breaker_type} drawdown={drawdown:.2%}",
                payload={"breaker_type": breaker_type, "drawdown": drawdown},
            ),
            ctx,
        )

    def notify_large_pnl(self, pnl: float, threshold: float, ctx: MonitoringContext) -> bool:
        return self.notify(
            NotificationEvent(
                event_type="large_pnl",
                title="Large P&L Move",
                message=f"pnl={pnl:.2f}, threshold={threshold:.2f}",
                payload={"pnl": pnl, "threshold": threshold},
            ),
            ctx,
        )

    def notify_data_feed_down(self, details: str, ctx: MonitoringContext) -> bool:
        return self.notify(
            NotificationEvent("data_feed_down", "Data Feed Down", details),
            ctx,
        )

    def notify_api_lost(self, details: str, ctx: MonitoringContext) -> bool:
        return self.notify(
            NotificationEvent("api_lost", "Broker API Lost", details),
            ctx,
        )

    def notify_hmm_retrained(self, model_path: str, ctx: MonitoringContext) -> bool:
        return self.notify(
            NotificationEvent("hmm_retrained", "HMM Retrained", f"Model updated: {model_path}"),
            ctx,
        )

    def notify_flicker_exceeded(self, flicker_rate: float, threshold: float, ctx: MonitoringContext) -> bool:
        return self.notify(
            NotificationEvent(
                "flicker_exceeded",
                "Regime Flicker Exceeded",
                f"flicker={flicker_rate:.1f}, threshold={threshold:.1f}",
                payload={"flicker_rate": flicker_rate, "threshold": threshold},
            ),
            ctx,
        )

    def _allowed(self, event_type: str) -> bool:
        now = datetime.now(timezone.utc)
        last = self._last_sent.get(event_type)
        if last is None:
            return True
        return now - last >= self.rate_limit

    def _send_webhook(self, event: NotificationEvent) -> None:
        if not self.webhook_url:
            return
        try:
            requests.post(
                self.webhook_url,
                json={
                    "event_type": event.event_type,
                    "title": event.title,
                    "message": event.message,
                    "payload": event.payload,
                },
                timeout=5.0,
            )
        except Exception as exc:
            logger.warning("webhook notification failed: %s", exc)

    def _send_email(self, event: NotificationEvent) -> None:
        if not (self.email_to and self.email_from and self.smtp_host):
            return
        msg = EmailMessage()
        msg["Subject"] = f"[Trading Monitor] {event.title}"
        msg["From"] = self.email_from
        msg["To"] = self.email_to
        msg.set_content(f"{event.message}\n\nPayload:\n{event.payload}")
        try:
            with smtplib.SMTP(self.smtp_host, self.smtp_port, timeout=8) as smtp:
                if self.smtp_tls:
                    smtp.starttls()
                if self.smtp_user and self.smtp_password:
                    smtp.login(self.smtp_user, self.smtp_password)
                smtp.send_message(msg)
        except Exception as exc:
            logger.warning("email notification failed: %s", exc)
