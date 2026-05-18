"""Alpaca stock bar fetches: retries when SIP is denied for a too-fresh window (Basic) or a key/feed mismatch."""

import logging
from datetime import datetime, timedelta, timezone

from alpaca.common.exceptions import APIError
from alpaca.data.enums import DataFeed
from alpaca.data.historical import StockHistoricalDataClient
from alpaca.data.models import BarSet
from alpaca.data.requests import StockBarsRequest

logger = logging.getLogger(__name__)

# Basic: SIP is not available for the last ~15 min; Algo+ should not need this. See:
# https://docs.alpaca.markets/docs/market-data-faq
SIP_RECENT_BUFFER_MIN = 16


def _recent_sip_error(exc: Exception) -> bool:
    text = (str(exc) or "").lower()
    if "recent sip" in text or "permit querying recent" in text:
        return True
    if isinstance(exc, APIError):
        try:
            if exc.message and "recent sip" in exc.message.lower():
                return True
        except Exception:
            pass
    return False


def get_stock_bars_sip_safe(
    client: StockHistoricalDataClient,
    request: StockBarsRequest,
) -> BarSet:
    """Fetch stock bars, retrying when Alpaca rejects *recent* SIP (Basic) or a too-fresh window.

    1) Original request. 2) Same feed with ``end`` at least ~16 min ago. 3) IEX with that window.
    """
    try:
        return client.get_stock_bars(request)
    except APIError as e:
        if not _recent_sip_error(e):
            raise
    # StockBarsRequest defaults `end` to *now* when only `limit` is set, which is always "recent" for SIP.
    now_naive_utc = datetime.now(timezone.utc).replace(tzinfo=None)
    stale_end = now_naive_utc - timedelta(minutes=SIP_RECENT_BUFFER_MIN)
    field_dict = request.model_dump(exclude_none=True)
    if field_dict.get("end") is not None:
        field_dict["end"] = min(field_dict["end"], stale_end)
    else:
        field_dict["end"] = stale_end

    r2 = StockBarsRequest(**field_dict)
    logger.info(
        "Retrying stock bars with end on or before %d minutes ago (SIP recent window).",
        SIP_RECENT_BUFFER_MIN,
    )
    try:
        return client.get_stock_bars(r2)
    except APIError as e:
        if not _recent_sip_error(e):
            raise
    # Last resort: IEX (allowed for recent data on Basic).
    field_dict["feed"] = DataFeed.IEX
    r3 = StockBarsRequest(**field_dict)
    logger.warning(
        "Falling back to IEX after SIP errors. With Algo+: use ALPACA_DATA_FEED=auto, "
        "set ALPACA_DATA_KEY/ALPACA_DATA_SECRET to the key pair with market data, "
        "or regenerate keys at https://app.alpaca.markets/ for the same account that shows the plan."
    )
    return client.get_stock_bars(r3)
