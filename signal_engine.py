"""Technical indicator logic — VWAP, EMA, RSI, ATR, Volume confluence model."""

import logging
import json
from typing import Any, Dict, List, Optional

import pandas as pd
import pandas_ta_classic as ta
from alpaca.data.historical import StockHistoricalDataClient
from alpaca.data.requests import StockBarsRequest
from alpaca.data.timeframe import TimeFrame

import config

logger = logging.getLogger(__name__)
DEBUG_LOG_PATH = "/Users/milnerr/Library/Mobile Documents/com~apple~CloudDocs/Coding/trading-bot-v3/.cursor/debug-08dfdc.log"
DEBUG_SESSION_ID = "08dfdc"


def _debug_log(run_id: str, hypothesis_id: str, location: str, message: str, data: Dict[str, Any]) -> None:
    # region agent log
    try:
        with open(DEBUG_LOG_PATH, "a", encoding="utf-8") as f:
            f.write(
                json.dumps(
                    {
                        "sessionId": DEBUG_SESSION_ID,
                        "runId": run_id,
                        "hypothesisId": hypothesis_id,
                        "location": location,
                        "message": message,
                        "data": data,
                        "timestamp": int(pd.Timestamp.utcnow().timestamp() * 1000),
                    }
                )
                + "\n"
            )
    except Exception:
        pass
    # endregion


class SignalEngine:
    """Calculates technical indicators and evaluates confluence for trade signals."""

    def __init__(self) -> None:
        self.data_client = StockHistoricalDataClient(
            api_key=config.ALPACA_KEY,
            secret_key=config.ALPACA_SECRET,
        )

    def fetch_bars(self, symbol: str, limit: int = 100) -> Optional[pd.DataFrame]:
        """Fetch 5-minute OHLCV bars from Alpaca."""
        try:
            request = StockBarsRequest(
                symbol_or_symbols=symbol,
                timeframe=TimeFrame.Minute,
                limit=limit,
            )
            bars = self.data_client.get_stock_bars(request)
            df = bars.df
            if df.empty:
                logger.warning("No bars returned for %s", symbol)
                return None
            if isinstance(df.index, pd.MultiIndex):
                df = df.droplevel("symbol")
            # region agent log
            _debug_log(
                run_id="pre-fix",
                hypothesis_id="H1_H2",
                location="signal_engine.py:fetch_bars:before_reset_index",
                message="Fetched bars index state",
                data={
                    "symbol": symbol,
                    "rows": len(df),
                    "index_type": type(df.index).__name__,
                    "index_name": str(df.index.name),
                    "columns": list(map(str, df.columns)),
                },
            )
            # endregion
            df = df.reset_index()
            df.columns = [c.lower() for c in df.columns]
            # region agent log
            _debug_log(
                run_id="pre-fix",
                hypothesis_id="H1_H3",
                location="signal_engine.py:fetch_bars:after_reset_index",
                message="Bars dataframe after reset_index",
                data={
                    "symbol": symbol,
                    "rows": len(df),
                    "index_type": type(df.index).__name__,
                    "has_timestamp_column": "timestamp" in df.columns,
                    "timestamp_dtype": str(df["timestamp"].dtype) if "timestamp" in df.columns else None,
                },
            )
            # endregion
            return df
        except Exception as e:
            logger.error("Failed to fetch bars for %s: %s", symbol, e)
            return None

    def calculate_indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add VWAP, EMA(9), EMA(21), RSI(14), ATR(14), and 20-bar volume average."""
        try:
            # region agent log
            _debug_log(
                run_id="pre-fix",
                hypothesis_id="H1_H2_H4",
                location="signal_engine.py:calculate_indicators:entry",
                message="Indicator calc input frame",
                data={
                    "rows": len(df),
                    "index_type": type(df.index).__name__,
                    "index_name": str(df.index.name),
                    "has_timestamp_column": "timestamp" in df.columns,
                    "timestamp_dtype": str(df["timestamp"].dtype) if "timestamp" in df.columns else None,
                },
            )
            # endregion
            df["vwap"] = ta.vwap(df["high"], df["low"], df["close"], df["volume"])
            df["ema9"] = ta.ema(df["close"], length=9)
            df["ema21"] = ta.ema(df["close"], length=21)
            df["rsi"] = ta.rsi(df["close"], length=14)
            df["atr"] = ta.atr(df["high"], df["low"], df["close"], length=14)
            df["vol_avg20"] = df["volume"].rolling(window=20).mean()
        except Exception as e:
            # region agent log
            _debug_log(
                run_id="pre-fix",
                hypothesis_id="H1_H2_H4_H5",
                location="signal_engine.py:calculate_indicators:exception",
                message="Indicator calc exception",
                data={
                    "error_type": type(e).__name__,
                    "error": str(e),
                    "index_type": type(df.index).__name__,
                    "index_name": str(df.index.name),
                    "has_timestamp_column": "timestamp" in df.columns,
                    "timestamp_dtype": str(df["timestamp"].dtype) if "timestamp" in df.columns else None,
                    "columns": list(map(str, df.columns)),
                },
            )
            # endregion
            logger.error("Indicator calculation failed: %s", e)
        return df

    def evaluate_signals(
        self, df: pd.DataFrame, sentiment_score: float
    ) -> Optional[Dict[str, Any]]:
        """Evaluate confluence model on the latest bar.

        Returns a signal dict with direction, confidence, individual signals, and ATR,
        or None if insufficient data.
        """
        if df is None or len(df) < 25:
            return None

        df = self.calculate_indicators(df)
        latest = df.iloc[-1]

        if pd.isna(latest.get("vwap")) or pd.isna(latest.get("atr")):
            return None

        close = latest["close"]
        vwap = latest["vwap"]
        ema9 = latest["ema9"]
        ema21 = latest["ema21"]
        rsi = latest["rsi"]
        volume = latest["volume"]
        vol_avg = latest["vol_avg20"]
        atr = latest["atr"]

        if pd.isna(rsi) or pd.isna(ema9) or pd.isna(ema21) or pd.isna(vol_avg):
            return None

        # Long signals
        long_vwap = close > vwap
        long_ema = ema9 > ema21
        long_rsi = rsi > config.RSI_LONG_MIN
        long_volume = volume > config.MIN_VOLUME_MULTIPLIER * vol_avg
        long_sentiment = sentiment_score > config.SENTIMENT_THRESHOLD

        long_signals = [long_vwap, long_ema, long_rsi, long_volume, long_sentiment]
        long_count = sum(long_signals)

        # Short signals
        short_vwap = close < vwap
        short_ema = ema9 < ema21
        short_rsi = rsi < config.RSI_SHORT_MAX
        short_volume = volume > config.MIN_VOLUME_MULTIPLIER * vol_avg
        short_sentiment = sentiment_score < (1 - config.SENTIMENT_THRESHOLD)

        short_signals = [short_vwap, short_ema, short_rsi, short_volume, short_sentiment]
        short_count = sum(short_signals)

        signal: Dict[str, Any] = {
            "direction": None,
            "confidence": 0,
            "close": close,
            "vwap": vwap,
            "ema9": ema9,
            "ema21": ema21,
            "rsi": rsi,
            "volume": volume,
            "vol_avg20": vol_avg,
            "atr": atr,
            "sentiment": sentiment_score,
            "long_signals": {
                "vwap": long_vwap,
                "ema_cross": long_ema,
                "rsi": long_rsi,
                "volume": long_volume,
                "sentiment": long_sentiment,
            },
            "short_signals": {
                "vwap": short_vwap,
                "ema_cross": short_ema,
                "rsi": short_rsi,
                "volume": short_volume,
                "sentiment": short_sentiment,
            },
        }

        if long_count >= config.SIGNAL_CONFLUENCE:
            signal["direction"] = "long"
            signal["confidence"] = long_count
        elif short_count >= config.SIGNAL_CONFLUENCE:
            signal["direction"] = "short"
            signal["confidence"] = short_count
        else:
            signal["confidence"] = max(long_count, short_count)

        return signal

    def premarket_scan(self, watchlist: List[str]) -> List[str]:
        """Filter watchlist by minimum ATR and volume activity.

        Returns symbols that meet ATR threshold.
        """
        qualified: List[str] = []
        for symbol in watchlist:
            try:
                df = self.fetch_bars(symbol, limit=100)
                if df is None or len(df) < 20:
                    continue
                df = self.calculate_indicators(df)
                latest = df.iloc[-1]
                atr = latest.get("atr", 0)
                if pd.notna(atr) and atr >= config.MIN_ATR:
                    qualified.append(symbol)
                    logger.info(
                        "Pre-market: %s qualifies — ATR=%.2f", symbol, atr
                    )
                else:
                    logger.info(
                        "Pre-market: %s filtered out — ATR=%.2f (min=%.2f)",
                        symbol, atr if pd.notna(atr) else 0, config.MIN_ATR,
                    )
            except Exception as e:
                logger.error("Pre-market scan error for %s: %s", symbol, e)
        return qualified
