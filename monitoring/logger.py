"""Structured JSON logging with rotating files and retention cleanup."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, asdict
from datetime import datetime, timedelta, timezone
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Any, Dict, Optional


@dataclass
class MonitoringContext:
    regime: str = "unknown"
    probability: float = 0.0
    equity: float = 0.0
    positions: int = 0
    daily_pnl: float = 0.0


class JsonContextFormatter(logging.Formatter):
    """JSON formatter that always includes monitoring context fields."""

    def format(self, record: logging.LogRecord) -> str:
        payload: Dict[str, Any] = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
            "regime": getattr(record, "regime", "unknown"),
            "probability": float(getattr(record, "probability", 0.0)),
            "equity": float(getattr(record, "equity", 0.0)),
            "positions": int(getattr(record, "positions", 0)),
            "daily_pnl": float(getattr(record, "daily_pnl", 0.0)),
        }
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        extra = getattr(record, "event_payload", None)
        if isinstance(extra, dict):
            payload["event_payload"] = extra
        return json.dumps(payload, default=str)


class MonitoringLogger:
    """Manages file loggers: main, trades, alerts, regime."""

    def __init__(
        self,
        *,
        log_dir: str = "data/logs",
        max_bytes: int = 10 * 1024 * 1024,
        retention_days: int = 30,
    ) -> None:
        self.log_dir = Path(log_dir)
        self.max_bytes = int(max_bytes)
        self.retention_days = int(retention_days)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.formatter = JsonContextFormatter()
        self.loggers = {
            "main": self._build_logger("main", self.log_dir / "main.log"),
            "trades": self._build_logger("trades", self.log_dir / "trades.log"),
            "alerts": self._build_logger("alerts", self.log_dir / "alerts.log"),
            "regime": self._build_logger("regime", self.log_dir / "regime.log"),
        }
        self.cleanup_old_logs()

    def _build_logger(self, name: str, path: Path) -> logging.Logger:
        lg = logging.getLogger(f"monitoring.{name}")
        lg.setLevel(logging.INFO)
        lg.propagate = False
        lg.handlers = []
        handler = RotatingFileHandler(
            filename=str(path),
            maxBytes=self.max_bytes,
            backupCount=64,
            encoding="utf-8",
        )
        handler.setFormatter(self.formatter)
        lg.addHandler(handler)
        return lg

    def log_main(
        self,
        message: str,
        ctx: MonitoringContext,
        *,
        level: int = logging.INFO,
        event_payload: Optional[Dict[str, Any]] = None,
    ) -> None:
        self.loggers["main"].log(level, message, extra=self._extra(ctx, event_payload))

    def log_trade(
        self,
        message: str,
        ctx: MonitoringContext,
        *,
        event_payload: Optional[Dict[str, Any]] = None,
    ) -> None:
        self.loggers["trades"].info(message, extra=self._extra(ctx, event_payload))

    def log_alert(
        self,
        message: str,
        ctx: MonitoringContext,
        *,
        event_payload: Optional[Dict[str, Any]] = None,
    ) -> None:
        self.loggers["alerts"].warning(message, extra=self._extra(ctx, event_payload))

    def log_regime(
        self,
        message: str,
        ctx: MonitoringContext,
        *,
        event_payload: Optional[Dict[str, Any]] = None,
    ) -> None:
        self.loggers["regime"].info(message, extra=self._extra(ctx, event_payload))

    def cleanup_old_logs(self) -> None:
        cutoff = datetime.now(timezone.utc) - timedelta(days=self.retention_days)
        for p in self.log_dir.glob("*.log*"):
            try:
                mtime = datetime.fromtimestamp(p.stat().st_mtime, tz=timezone.utc)
                if mtime < cutoff:
                    p.unlink(missing_ok=True)
            except OSError:
                continue

    @staticmethod
    def _extra(ctx: MonitoringContext, event_payload: Optional[Dict[str, Any]]) -> Dict[str, Any]:
        out = asdict(ctx)
        if event_payload:
            out["event_payload"] = event_payload
        return out
