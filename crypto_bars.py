"""Alpaca crypto OHLCV fetches (BTC/USD, etc.) for backtests and tooling."""

from __future__ import annotations

import logging

from alpaca.common.exceptions import APIError
from alpaca.data.historical import CryptoHistoricalDataClient
from alpaca.data.models import BarSet
from alpaca.data.requests import CryptoBarsRequest

logger = logging.getLogger(__name__)


def get_crypto_bars(client: CryptoHistoricalDataClient, request: CryptoBarsRequest) -> BarSet:
    """Fetch crypto bars; on API error log and re-raise (no SIP/IEX fallback)."""
    try:
        return client.get_crypto_bars(request)
    except APIError as e:
        logger.error("get_crypto_bars failed: %s", e)
        raise
