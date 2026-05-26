#!/usr/bin/env python3
"""Download and cache historical backtest datasets."""

from __future__ import annotations

import argparse
import json
import os
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd
import yfinance as yf
from dotenv import load_dotenv

from src.broker.alpaca_client import DataFeed, StockBarsRequest, StockHistoricalDataClient, TimeFrame


NY_TZ = "America/New_York"
UTC_TZ = "UTC"


def _metadata_payload(
    source: str,
    start: str,
    end: str,
    row_count: int,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    payload = {
        "downloaded_at_utc": datetime.utcnow().isoformat() + "Z",
        "source": source,
        "start": start,
        "end": end,
        "row_count": row_count,
    }
    if extra:
        payload.update(extra)
    return payload


def _save_parquet_with_metadata(
    df: pd.DataFrame,
    parquet_path: Path,
    metadata_path: Path,
    metadata: dict[str, Any],
) -> None:
    parquet_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(parquet_path, index=False)
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")


def _initialise_alpaca_client(feed: str) -> StockHistoricalDataClient:
    load_dotenv()
    api_key = os.getenv("ALPACA_API_KEY")
    secret_key = os.getenv("ALPACA_SECRET_KEY")
    if not api_key or not secret_key:
        raise ValueError("ALPACA_API_KEY and ALPACA_SECRET_KEY are required")
    _ = feed  # parity with config, currently only SIP is used below
    return StockHistoricalDataClient(api_key, secret_key)


def _alpaca_feed_enum(feed: str) -> Any:
    if DataFeed is None:
        return feed
    return DataFeed.SIP if str(feed).lower() == "sip" else DataFeed.IEX


def download_spy_minute(
    client: StockHistoricalDataClient,
    start: datetime,
    end: datetime,
    feed: str,
) -> pd.DataFrame:
    request = StockBarsRequest(
        symbol_or_symbols="SPY",
        timeframe=TimeFrame.Minute if TimeFrame is not None else "1Min",
        start=start,
        end=end,
        feed=_alpaca_feed_enum(feed),
        adjustment="split",
    )
    bars = client.get_stock_bars(request)
    df = getattr(bars, "df", bars).copy()
    if isinstance(df.index, pd.MultiIndex):
        df = df.xs("SPY", level="symbol").reset_index()
    elif "timestamp" not in df.columns:
        df = df.reset_index().rename(columns={"index": "timestamp"})

    df["timestamp_utc"] = pd.to_datetime(df["timestamp"], utc=True)
    df["timestamp_et"] = df["timestamp_utc"].dt.tz_convert(NY_TZ)
    df["symbol"] = "SPY"
    session_time = df["timestamp_et"].dt.time
    in_regular = (session_time >= datetime.strptime("09:30", "%H:%M").time()) & (
        session_time < datetime.strptime("16:00", "%H:%M").time()
    )
    df = df.loc[in_regular].copy()

    columns = [
        "timestamp_et",
        "timestamp_utc",
        "symbol",
        "open",
        "high",
        "low",
        "close",
        "volume",
        "trade_count",
        "vwap",
    ]
    return df[columns].sort_values("timestamp_utc").reset_index(drop=True)


def download_spy_daily(
    client: StockHistoricalDataClient,
    start: datetime,
    end: datetime,
    feed: str,
) -> pd.DataFrame:
    request = StockBarsRequest(
        symbol_or_symbols="SPY",
        timeframe=TimeFrame.Day if TimeFrame is not None else "1Day",
        start=start,
        end=end,
        feed=_alpaca_feed_enum(feed),
        adjustment="split",
    )
    bars = client.get_stock_bars(request)
    df = getattr(bars, "df", bars).copy()
    if isinstance(df.index, pd.MultiIndex):
        df = df.xs("SPY", level="symbol").reset_index()
    elif "timestamp" not in df.columns:
        df = df.reset_index().rename(columns={"index": "timestamp"})
    df["date"] = pd.to_datetime(df["timestamp"]).dt.date
    df["symbol"] = "SPY"
    return (
        df[["date", "symbol", "open", "high", "low", "close", "volume"]]
        .sort_values("date")
        .reset_index(drop=True)
    )


def download_vix_daily(start: datetime, end: datetime) -> pd.DataFrame:
    history = yf.Ticker("^VIX").history(
        start=start.date().isoformat(),
        end=end.date().isoformat(),
        interval="1d",
    )
    if history.empty:
        raise ValueError("No VIX data returned from yfinance")
    df = history.reset_index().rename(
        columns={"Date": "date", "Open": "open", "High": "high", "Low": "low", "Close": "close"}
    )
    df["date"] = pd.to_datetime(df["date"]).dt.date
    df["vix_regime"] = df["close"].apply(_vix_regime)
    return (
        df[["date", "open", "high", "low", "close", "vix_regime"]]
        .sort_values("date")
        .reset_index(drop=True)
    )


def _vix_regime(vix_value: float) -> str:
    value = float(vix_value)
    if value < 20:
        return "NORMAL"
    if value < 40:
        return "ELEVATED"
    if value < 60:
        return "EXTREME"
    return "EMERGENCY"


def cli() -> None:
    parser = argparse.ArgumentParser(description="Download SPY/VIX datasets for walk-forward backtests")
    parser.add_argument("--start", required=True, help="Start date YYYY-MM-DD")
    parser.add_argument("--end", required=True, help="End date YYYY-MM-DD")
    parser.add_argument("--feed", default="sip", choices=["sip", "iex"], help="Alpaca data feed")
    parser.add_argument("--raw-dir", default="data/raw", help="Output raw-data directory")
    args = parser.parse_args()

    start = pd.Timestamp(args.start, tz=UTC_TZ).to_pydatetime()
    end = pd.Timestamp(args.end, tz=UTC_TZ).to_pydatetime()
    raw_dir = Path(args.raw_dir)

    client = _initialise_alpaca_client(args.feed)
    spy_minute = download_spy_minute(client, start, end, args.feed)
    spy_daily = download_spy_daily(client, start, end, args.feed)
    vix_daily = download_vix_daily(start, end)

    _save_parquet_with_metadata(
        spy_minute,
        raw_dir / "spy_1min.parquet",
        raw_dir / "metadata_spy_1min.json",
        _metadata_payload(
            source="alpaca",
            start=args.start,
            end=args.end,
            row_count=len(spy_minute),
            extra={"feed": args.feed, "adjustment": "split", "symbol": "SPY", "timeframe": "1Min"},
        ),
    )
    _save_parquet_with_metadata(
        spy_daily,
        raw_dir / "spy_daily.parquet",
        raw_dir / "metadata_spy_daily.json",
        _metadata_payload(
            source="alpaca",
            start=args.start,
            end=args.end,
            row_count=len(spy_daily),
            extra={"feed": args.feed, "adjustment": "split", "symbol": "SPY", "timeframe": "1Day"},
        ),
    )
    _save_parquet_with_metadata(
        vix_daily,
        raw_dir / "vix_daily.parquet",
        raw_dir / "metadata_vix_daily.json",
        _metadata_payload(
            source="yfinance",
            start=args.start,
            end=args.end,
            row_count=len(vix_daily),
            extra={"ticker": "^VIX", "interval": "1d"},
        ),
    )
    print(f"Saved datasets to {raw_dir}")


if __name__ == "__main__":
    cli()
