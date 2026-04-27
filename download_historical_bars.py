#!/usr/bin/env python3
"""
download_historical_bars.py
----------------------------
Downloads 180 days of Alpaca historical bars (1-minute by default) for one or
more tickers and saves them as CSV files to /Users/milnerr/Downloads.

Usage examples:
  python download_historical_bars.py TSLA
  python download_historical_bars.py TSLA NVDA AAPL
  python download_historical_bars.py TSLA --timeframe 5Min
  python download_historical_bars.py TSLA --days 90 --feed sip
"""

import os
import argparse
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv
from alpaca.data.historical import StockHistoricalDataClient
from alpaca.data.requests import StockBarsRequest
from alpaca.data.timeframe import TimeFrame, TimeFrameUnit
from alpaca.data.enums import DataFeed


# ── Output directory ──────────────────────────────────────────────────────────
DOWNLOAD_DIR = Path("/Users/milnerr/Downloads")


# ── Helpers ───────────────────────────────────────────────────────────────────

TIMEFRAME_MAP = {
    "1min":  TimeFrame(1,  TimeFrameUnit.Minute),
    "5min":  TimeFrame(5,  TimeFrameUnit.Minute),
    "15min": TimeFrame(15, TimeFrameUnit.Minute),
    "30min": TimeFrame(30, TimeFrameUnit.Minute),
    "1hour": TimeFrame(1,  TimeFrameUnit.Hour),
    "1day":  TimeFrame.Day,
    "day":   TimeFrame.Day,
    "daily": TimeFrame.Day,
}


def parse_timeframe(value: str) -> TimeFrame:
    key = value.strip().lower()
    if key not in TIMEFRAME_MAP:
        valid = ", ".join(TIMEFRAME_MAP.keys())
        raise argparse.ArgumentTypeError(
            f"Invalid timeframe '{value}'. Valid options: {valid}"
        )
    return TIMEFRAME_MAP[key]


def safe_name(value: str) -> str:
    """Strip spaces and slashes for use in filenames."""
    return value.strip().replace(" ", "").replace("/", "-")


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Download Alpaca historical bars to CSV.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python download_historical_bars.py TSLA
  python download_historical_bars.py TSLA NVDA AMD
  python download_historical_bars.py TSLA --timeframe 5Min --days 90
  python download_historical_bars.py SPY QQQ --feed sip
        """,
    )

    parser.add_argument(
        "tickers",
        nargs="+",
        help="One or more ticker symbols (e.g. TSLA NVDA AAPL)",
    )
    parser.add_argument(
        "--timeframe",
        default="1Min",
        help=(
            "Bar timeframe: 1Min, 5Min, 15Min, 30Min, 1Hour, 1Day. "
            "Default: 1Min"
        ),
    )
    parser.add_argument(
        "--days",
        type=int,
        default=180,
        help="Number of calendar days of history. Default: 180",
    )
    parser.add_argument(
        "--feed",
        choices=["iex", "sip"],
        default="sip",
        help=(
            "Market data feed. Use 'sip' for paid Alpaca plan (default), "
            "'iex' for free plan."
        ),
    )

    args = parser.parse_args()

    # ── Credentials ───────────────────────────────────────────────────────────
    # Load .env from current directory and common project locations
    load_dotenv()
    load_dotenv(dotenv_path=Path.home() / "trading-bot" / ".env", override=False)

    api_key = (
        os.getenv("ALPACAPAPERKEY")
        or os.getenv("ALPACA_PAPER_KEY")
        or os.getenv("APCA_API_KEY_ID")
    )
    api_secret = (
        os.getenv("ALPACAPAPERSECRET")
        or os.getenv("ALPACA_PAPER_SECRET")
        or os.getenv("APCA_API_SECRET_KEY")
    )

    if not api_key or not api_secret:
        raise SystemExit(
            "\n[ERROR] Alpaca API keys not found.\n"
            "Make sure your .env file contains:\n"
            "  ALPACAPAPERKEY=your_paper_api_key\n"
            "  ALPACAPAPERSECRET=your_paper_api_secret\n"
            "Or run this script from inside the trading-bot directory."
        )

    # ── Parameters ────────────────────────────────────────────────────────────
    tickers    = [t.upper().strip() for t in args.tickers]
    timeframe  = parse_timeframe(args.timeframe)
    feed       = DataFeed.IEX if args.feed == "iex" else DataFeed.SIP

    end   = datetime.now(timezone.utc)
    start = end - timedelta(days=args.days)

    print(f"\n{'='*55}")
    print(f"  Tickers   : {', '.join(tickers)}")
    print(f"  Timeframe : {args.timeframe}")
    print(f"  Period    : {start.strftime('%Y-%m-%d')} → {end.strftime('%Y-%m-%d')} ({args.days}d)")
    print(f"  Feed      : {args.feed.upper()}")
    print(f"  Output    : {DOWNLOAD_DIR}")
    print(f"{'='*55}\n")

    # ── Download ──────────────────────────────────────────────────────────────
    client = StockHistoricalDataClient(api_key, api_secret)

    request = StockBarsRequest(
        symbol_or_symbols=tickers,
        timeframe=timeframe,
        start=start,
        end=end,
        feed=feed,
    )

    print("Fetching bars from Alpaca... (this may take a moment for 1Min bars)")
    bars = client.get_stock_bars(request).df

    if bars.empty:
        raise SystemExit(
            "\n[ERROR] No bars returned. Possible reasons:\n"
            "  - Ticker symbol is invalid\n"
            "  - Date range has no trading days\n"
            "  - Free IEX feed has limited coverage — try --feed sip\n"
            "  - Check your API key permissions\n"
        )

    bars = bars.reset_index()

    # ── Save ──────────────────────────────────────────────────────────────────
    DOWNLOAD_DIR.mkdir(parents=True, exist_ok=True)

    ticker_part    = "_".join(tickers)
    start_str      = start.strftime("%Y%m%d")
    end_str        = end.strftime("%Y%m%d")
    timeframe_part = safe_name(args.timeframe)

    filename = (
        f"{ticker_part}_{timeframe_part}_{args.days}d_"
        f"{start_str}_to_{end_str}.csv"
    )
    output_path = DOWNLOAD_DIR / filename

    bars.to_csv(output_path, index=False)

    print(f"[OK] Saved {len(bars):,} rows → {output_path}")
    print(f"\nColumns : {list(bars.columns)}")
    print(f"\nSample (last 3 rows):")
    print(bars.tail(3).to_string(index=False))
    print(f"\nUpload '{filename}' to Perplexity for analysis.\n")


if __name__ == "__main__":
    main()
