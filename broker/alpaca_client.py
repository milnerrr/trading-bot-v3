"""Thin Alpaca SDK wrapper with startup health checks and retry logic."""

from __future__ import annotations

import logging
import os
import time
from typing import Any, Callable, Iterable, Optional

from alpaca.trading.client import TradingClient
from dotenv import load_dotenv

import config

logger = logging.getLogger(__name__)

PAPER_URL = "https://paper-api.alpaca.markets/v2"
LIVE_URL = "https://api.alpaca.markets"


class AlpacaClient:
    """Trading API wrapper with safe-mode live confirmation + reconnect."""

    def __init__(
        self,
        *,
        paper_trading: Optional[bool] = None,
        require_live_confirmation: bool = True,
        max_retries: int = 5,
        backoff_initial_seconds: float = 1.0,
        backoff_max_seconds: float = 16.0,
    ) -> None:
        load_dotenv()
        self.paper_trading = bool((config.MODE == "paper") if paper_trading is None else paper_trading)
        self.max_retries = max(1, int(max_retries))
        self.backoff_initial_seconds = float(backoff_initial_seconds)
        self.backoff_max_seconds = float(backoff_max_seconds)

        self.base_url = PAPER_URL if self.paper_trading else LIVE_URL
        self.api_key = os.getenv("ALPACA_PAPER_KEY") if self.paper_trading else os.getenv("ALPACA_LIVE_KEY")
        self.api_secret = os.getenv("ALPACA_PAPER_SECRET") if self.paper_trading else os.getenv("ALPACA_LIVE_SECRET")

        if not self.api_key or not self.api_secret:
            mode_name = "paper" if self.paper_trading else "live"
            raise RuntimeError(f"Missing Alpaca credentials for {mode_name} mode in .env")

        if (not self.paper_trading) and require_live_confirmation:
            self._confirm_live_mode()

        self.client: Optional[TradingClient] = None
        self._connect()
        self.health_check()

    def _confirm_live_mode(self) -> None:
        prompt = "⚠️LIVE TRADING MODE includes financial risks. Type YES to confirm:"
        response = input(prompt + " ").strip()
        if response != "YES":
            raise RuntimeError("Live trading confirmation declined")

    def _connect(self) -> None:
        self.client = TradingClient(
            api_key=self.api_key,
            secret_key=self.api_secret,
            paper=self.paper_trading,
            url_override=self.base_url,
        )

    def _call_with_reconnect(self, fn: Callable[[], Any], call_name: str) -> Any:
        delay = self.backoff_initial_seconds
        last_exc: Optional[Exception] = None
        for attempt in range(1, self.max_retries + 1):
            try:
                if self.client is None:
                    self._connect()
                return fn()
            except Exception as exc:  # pragma: no cover - network path
                last_exc = exc
                logger.warning(
                    "alpaca_call_failed name=%s attempt=%d/%d err=%s",
                    call_name,
                    attempt,
                    self.max_retries,
                    exc,
                )
                self._connect()
                if attempt < self.max_retries:
                    time.sleep(delay)
                    delay = min(delay * 2.0, self.backoff_max_seconds)
        raise RuntimeError(f"Alpaca call failed after retries: {call_name}") from last_exc

    def health_check(self) -> None:
        """Startup verification + reconnect sanity."""
        account = self.get_account()
        clock = self.get_clock()
        logger.info(
            "alpaca_health_ok mode=%s status=%s equity=%s is_open=%s",
            "paper" if self.paper_trading else "live",
            getattr(account, "status", "unknown"),
            getattr(account, "equity", "unknown"),
            getattr(clock, "is_open", "unknown"),
        )

    def get_account(self) -> Any:
        return self._call_with_reconnect(lambda: self.client.get_account(), "get_account")

    def get_positions(self) -> Iterable[Any]:
        return self._call_with_reconnect(lambda: self.client.get_all_positions(), "get_positions")

    def get_order_history(self, limit: int = 200, status: str = "all") -> Iterable[Any]:
        from alpaca.trading.requests import GetOrdersRequest

        req = GetOrdersRequest(status=status, limit=int(limit), nested=True)
        return self._call_with_reconnect(lambda: self.client.get_orders(filter=req), "get_order_history")

    def is_market_open(self) -> bool:
        return bool(getattr(self.get_clock(), "is_open", False))

    def get_clock(self) -> Any:
        return self._call_with_reconnect(lambda: self.client.get_clock(), "get_clock")

    def get_available_margin(self) -> float:
        account = self.get_account()
        return float(getattr(account, "buying_power", 0.0))

