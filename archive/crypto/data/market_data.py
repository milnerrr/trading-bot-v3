"""Market data access helpers (historical + websocket bars/quotes)."""

from __future__ import annotations

import logging
import threading
from datetime import datetime
from typing import Any, Callable, Dict, Iterable, Optional, Union

import pandas as pd
from alpaca.data.enums import DataFeed
from alpaca.data.historical import CryptoHistoricalDataClient, StockHistoricalDataClient
from alpaca.data.live import CryptoDataStream, StockDataStream
from alpaca.data.requests import (
    CryptoBarsRequest,
    CryptoLatestBarRequest,
    CryptoLatestQuoteRequest,
    CryptoSnapshotRequest,
    StockBarsRequest,
    StockLatestBarRequest,
    StockLatestQuoteRequest,
    StockSnapshotRequest,
)
from alpaca.data.timeframe import TimeFrame
from dotenv import load_dotenv

import config

logger = logging.getLogger(__name__)


class MarketDataClient:
    """Unified market data API with gap-aware historical output (US equities or Alpaca crypto)."""

    def __init__(self) -> None:
        load_dotenv()
        self._crypto = config.is_crypto_market()
        if self._crypto:
            self.historical = CryptoHistoricalDataClient(
                api_key=config.ALPACA_DATA_KEY,
                secret_key=config.ALPACA_DATA_SECRET,
            )
            self.stream: Union[StockDataStream, CryptoDataStream] = CryptoDataStream(
                api_key=config.ALPACA_DATA_KEY,
                secret_key=config.ALPACA_DATA_SECRET,
                feed=config.ALPACA_CRYPTO_FEED,
            )
        else:
            self.historical = StockHistoricalDataClient(
                api_key=config.ALPACA_DATA_KEY,
                secret_key=config.ALPACA_DATA_SECRET,
            )
            stream_feed = config.ALPACA_DATA_FEED if config.ALPACA_DATA_FEED is not None else DataFeed.IEX
            self.stream = StockDataStream(
                api_key=config.ALPACA_DATA_KEY,
                secret_key=config.ALPACA_DATA_SECRET,
                feed=stream_feed,
            )
        self._stream_thread: Optional[threading.Thread] = None
        self._latest_bars: Dict[str, Any] = {}
        self._latest_quotes: Dict[str, Any] = {}

    def get_historical_bars(
        self,
        symbol: str,
        timeframe: TimeFrame,
        start: datetime,
        end: datetime,
    ) -> pd.DataFrame:
        if self._crypto:
            req = CryptoBarsRequest(symbol_or_symbols=[symbol], timeframe=timeframe, start=start, end=end)
            bars = self.historical.get_crypto_bars(req).df
        else:
            req = StockBarsRequest(
                symbol_or_symbols=[symbol],
                timeframe=timeframe,
                start=start,
                end=end,
                feed=config.ALPACA_DATA_FEED,
            )
            bars = self.historical.get_stock_bars(req).df
        if bars.empty:
            return bars
        if isinstance(bars.index, pd.MultiIndex):
            bars = bars.xs(symbol, level=0)
        bars = bars.sort_index()
        bars = bars.ffill(limit=1)
        return bars

    def subscribe_bars(self, symbols: Iterable[str], timeframe: TimeFrame, callback: Callable[[Any], None]) -> None:
        async def _on_bar(bar: Any) -> None:
            self._latest_bars[str(bar.symbol)] = bar
            callback(bar)

        tf = str(timeframe)
        if not self._crypto and tf not in {"1Min", "1Day"}:
            logger.warning(
                "StockDataStream supports minute/daily handlers by method; using minute bars for timeframe=%s",
                tf,
            )
        symbol_list = list(symbols)
        self.stream.subscribe_bars(_on_bar, *symbol_list)
        self._ensure_stream_running()

    def subscribe_quotes(self, symbols: Iterable[str], callback: Callable[[Any], None]) -> None:
        async def _on_quote(q: Any) -> None:
            self._latest_quotes[str(q.symbol)] = q
            callback(q)

        symbol_list = list(symbols)
        self.stream.subscribe_quotes(_on_quote, *symbol_list)
        self._ensure_stream_running()

    def get_latest_bar(self, symbol: str) -> Any:
        cached = self._latest_bars.get(symbol)
        if cached is not None:
            return cached
        if self._crypto:
            req = CryptoLatestBarRequest(symbol_or_symbols=[symbol])
            resp = self.historical.get_crypto_latest_bar(req)
        else:
            req = StockLatestBarRequest(symbol_or_symbols=[symbol], feed=config.ALPACA_DATA_FEED)
            resp = self.historical.get_stock_latest_bar(req)
        return resp[symbol]

    def get_latest_quote(self, symbol: str) -> Any:
        cached = self._latest_quotes.get(symbol)
        if cached is not None:
            return cached
        if self._crypto:
            req = CryptoLatestQuoteRequest(symbol_or_symbols=[symbol])
            resp = self.historical.get_crypto_latest_quote(req)
        else:
            req = StockLatestQuoteRequest(symbol_or_symbols=[symbol], feed=config.ALPACA_DATA_FEED)
            resp = self.historical.get_stock_latest_quote(req)
        return resp[symbol]

    def get_snapshot(self, symbol: str) -> Any:
        if self._crypto:
            req = CryptoSnapshotRequest(symbol_or_symbols=[symbol])
            resp = self.historical.get_crypto_snapshot(req)
        else:
            req = StockSnapshotRequest(symbol_or_symbols=[symbol], feed=config.ALPACA_DATA_FEED)
            resp = self.historical.get_stock_snapshot(req)
        return resp[symbol]

    def stop_stream(self) -> None:
        try:
            self.stream.stop()
        except Exception as exc:
            logger.warning("market_data_stream_stop_failed err=%s", exc)

    def _ensure_stream_running(self) -> None:
        if self._stream_thread and self._stream_thread.is_alive():
            return

        def _runner() -> None:
            try:
                self.stream.run()
            except Exception as exc:
                logger.error("market_data_stream_error err=%s", exc)

        self._stream_thread = threading.Thread(target=_runner, daemon=True, name="alpaca-data-stream")
        self._stream_thread.start()
