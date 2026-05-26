"""Thin wrapper around alpaca-py trading and stock data clients."""

from __future__ import annotations

import os
from datetime import datetime
from typing import Any

import pandas as pd
from dotenv import load_dotenv

try:  # pragma: no cover - exercised only when alpaca-py is installed and credentials exist
    from alpaca.data import StockHistoricalDataClient
    try:
        # alpaca-py >=0.40 moved live streams under alpaca.data.live.
        from alpaca.data import StockDataStream
    except ImportError:
        from alpaca.data.live import StockDataStream
    from alpaca.data.enums import DataFeed
    from alpaca.data.requests import StockBarsRequest
    from alpaca.data.timeframe import TimeFrame
    from alpaca.trading.client import TradingClient
    from alpaca.trading.stream import TradingStream
except ImportError:  # pragma: no cover - lets unit tests import without broker dependencies
    StockDataStream = None
    StockHistoricalDataClient = None
    DataFeed = None
    StockBarsRequest = None
    TimeFrame = None
    TradingClient = None
    TradingStream = None


class AlpacaClient:
    """Owns Alpaca TradingClient, StockHistoricalDataClient, and StockDataStream."""

    def __init__(
        self,
        api_key: str | None = None,
        secret_key: str | None = None,
        paper: bool | None = None,
        data_feed: str | None = None,
    ) -> None:
        load_dotenv()
        if TradingClient is None:
            raise ImportError("alpaca-py is required to use AlpacaClient")

        self.api_key = api_key or os.getenv("ALPACA_API_KEY")
        self.secret_key = secret_key or os.getenv("ALPACA_SECRET_KEY")
        if not self.api_key or not self.secret_key:
            raise ValueError("ALPACA_API_KEY and ALPACA_SECRET_KEY are required")

        self.paper = self._env_bool("ALPACA_PAPER", True) if paper is None else paper
        self.data_feed = (data_feed or os.getenv("ALPACA_DATA_FEED", "sip")).lower()
        self.feed_enum = self._feed_enum(self.data_feed)
        self.trading_client = TradingClient(self.api_key, self.secret_key, paper=self.paper)
        self.trading_stream = TradingStream(self.api_key, self.secret_key, paper=self.paper)
        self.data_client = StockHistoricalDataClient(self.api_key, self.secret_key)
        self.data_stream = StockDataStream(self.api_key, self.secret_key, feed=self.feed_enum)

    def get_account(self) -> Any:
        return self.trading_client.get_account()

    def get_buying_power(self) -> float:
        return float(self.get_account().buying_power)

    def get_equity(self) -> float:
        return float(self.get_account().equity)

    def get_positions(self) -> list[Any]:
        return list(self.trading_client.get_all_positions())

    def get_position(self, symbol: str) -> Any | None:
        try:
            return self.trading_client.get_open_position(symbol)
        except Exception:
            return None

    def get_clock(self) -> Any:
        return self.trading_client.get_clock()

    def is_market_open(self) -> bool:
        return bool(self.get_clock().is_open)

    def subscribe_trade_updates(self, callback: Any) -> None:
        self.trading_stream.subscribe_trade_updates(callback)

    def run_trading_stream(self) -> None:
        self.trading_stream.run()

    def run_data_stream(self) -> None:
        self.data_stream.run()

    def stop_streams(self) -> None:
        for name, stream in (("trading", self.trading_stream), ("data", self.data_stream)):
            try:
                stream.stop()
            except Exception:
                continue

    def get_historical_bars(
        self,
        symbol: str,
        timeframe: Any,
        start: datetime,
        end: datetime,
    ) -> pd.DataFrame:
        request = StockBarsRequest(
            symbol_or_symbols=symbol,
            timeframe=timeframe,
            start=start,
            end=end,
            feed=self.feed_enum,
        )
        bars = self.data_client.get_stock_bars(request)
        return self._bars_to_dataframe(bars, symbol)

    @staticmethod
    def _bars_to_dataframe(bars: Any, symbol: str) -> pd.DataFrame:
        df = getattr(bars, "df", bars)
        if df is None:
            return pd.DataFrame(columns=["timestamp", "open", "high", "low", "close", "volume"])
        df = df.copy()
        if isinstance(df.index, pd.MultiIndex):
            if "symbol" in df.index.names:
                df = df.xs(symbol, level="symbol")
            df = df.reset_index()
        elif "timestamp" not in df.columns:
            df = df.reset_index().rename(columns={"index": "timestamp"})
        cols = ["timestamp", "open", "high", "low", "close", "volume"]
        return df[[col for col in cols if col in df.columns]].sort_values("timestamp").reset_index(drop=True)

    @staticmethod
    def _env_bool(name: str, default: bool) -> bool:
        value = os.getenv(name)
        if value is None:
            return default
        return value.lower() in {"1", "true", "yes", "on"}

    @staticmethod
    def _feed_enum(feed: str) -> Any:
        if DataFeed is None:
            return feed
        return DataFeed.SIP if feed.lower() == "sip" else DataFeed.IEX
