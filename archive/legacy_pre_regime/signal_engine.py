"""Technical indicator logic — VWAP, EMA, RSI, ATR, Volume confluence model."""

import logging
from datetime import timedelta
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
import pandas_ta_classic as ta
from alpaca.data.historical import StockHistoricalDataClient
from alpaca.data.requests import StockBarsRequest
from alpaca.data.timeframe import TimeFrame, TimeFrameUnit

import config
from stock_bars import get_stock_bars_sip_safe

logger = logging.getLogger(__name__)

try:
    import talib

    TALIB_AVAILABLE = True
except ImportError:
    talib = None  # type: ignore[misc, assignment]
    TALIB_AVAILABLE = False

# Log TA-Lib missing at most once per process (backtests call ADX every bar).
_talib_unavailable_logged = False


def _min_bars_required(symbol: Optional[str]) -> int:
    """Bars needed for EMA trend filter and optional TA-Lib ADX."""
    n = 25
    if config.TREND_FILTER_ENABLED:
        n = max(n, config.TREND_FILTER_EMA + 5)
    if bool(config.get_config_value(symbol, "use_talib")):
        mode = str(config.get_config_value(symbol, "talib_confirmation_mode")).strip().lower()
        if mode == "adx":
            adx_p = int(config.get_config_value(symbol, "adx_period"))
            n = max(n, adx_p * 2 + 5)
    return n


def _compute_talib_adx(
    df: pd.DataFrame,
    symbol: Optional[str],
) -> Tuple[Optional[float], bool]:
    """Return (latest_adx_value_or_None, pass_vs_threshold). On failure, (None, False)."""
    use = bool(config.get_config_value(symbol, "use_talib"))
    mode = str(config.get_config_value(symbol, "talib_confirmation_mode")).strip().lower()
    if not use or mode != "adx":
        return None, False
    period = int(config.get_config_value(symbol, "adx_period"))
    adx_min = float(config.get_config_value(symbol, "adx_min"))

    if not TALIB_AVAILABLE:
        global _talib_unavailable_logged
        if not _talib_unavailable_logged:
            _talib_unavailable_logged = True
            logger.warning(
                "TA-Lib not installed — talib_adx treated as False for all symbols "
                "(install TA-Lib C library + Python bindings; this message is shown once per run)",
            )
        return None, False

    try:
        high = df["high"].astype(float).values
        low = df["low"].astype(float).values
        close = df["close"].astype(float).values
        adx_series = talib.ADX(high, low, close, timeperiod=period)
        last = float(adx_series[-1])
        if pd.isna(last):
            logger.warning("ADX is NaN for %s — talib_adx treated as False", symbol or "?")
            return None, False
        ok = last >= adx_min
        return last, ok
    except Exception as e:
        logger.warning(
            "ADX computation failed for %s: %s — talib_adx treated as False",
            symbol or "?",
            e,
        )
        return None, False


def _log_confluence_debug(
    symbol: Optional[str],
    direction: str,
    checks: Dict[str, bool],
    passed: int,
    total_slots: int,
    required: int,
    adx_value: Optional[float],
    use_talib_adx: bool,
) -> None:
    chk = {k: bool(v) for k, v in checks.items()}
    adx_str = (
        f"{adx_value:.4f}"
        if adx_value is not None and pd.notna(adx_value)
        else "n/a"
    )
    logger.debug(
        "confluence candidate symbol=%s direction=%s checks=%s passed=%d/%d required=%d talib_adx_enabled=%s adx=%s",
        symbol or "?",
        direction,
        chk,
        passed,
        total_slots,
        required,
        use_talib_adx,
        adx_str,
    )


class SignalEngine:
    """Calculates technical indicators and evaluates confluence for trade signals."""

    def __init__(self) -> None:
        self.data_client = StockHistoricalDataClient(
            api_key=config.ALPACA_DATA_KEY,
            secret_key=config.ALPACA_DATA_SECRET,
        )

    def fetch_bars(self, symbol: str, limit: int = 100) -> Optional[pd.DataFrame]:
        """Fetch 5-minute OHLCV bars from Alpaca."""
        try:
            effective_limit = 78
            end_utc = pd.Timestamp.now(tz="UTC")
            # Primary rolling window sized for 78 x 5-minute candles (+buffer).
            start_utc = end_utc - timedelta(minutes=max((effective_limit * 5) + 15, 90))
            request = StockBarsRequest(
                symbol_or_symbols=symbol,
                timeframe=TimeFrame(5, TimeFrameUnit.Minute),
                start=start_utc.to_pydatetime(),
                end=end_utc.to_pydatetime(),
                limit=effective_limit,
                feed=config.ALPACA_BARS_FEED,
            )
            bars = get_stock_bars_sip_safe(self.data_client, request)
            df = bars.df
            if df.empty:
                # Out-of-hours can legitimately have no recent bars. Retry with a wider window
                # and keep the same timeframe/limit to get the latest available completed bars.
                wide_start_utc = end_utc - timedelta(hours=24)
                wide_request = StockBarsRequest(
                    symbol_or_symbols=symbol,
                    timeframe=TimeFrame(5, TimeFrameUnit.Minute),
                    start=wide_start_utc.to_pydatetime(),
                    end=end_utc.to_pydatetime(),
                    limit=effective_limit,
                    feed=config.ALPACA_BARS_FEED,
                )
                bars = get_stock_bars_sip_safe(self.data_client, wide_request)
                df = bars.df
                if df.empty:
                    logger.warning("No bars returned for %s (primary and 24h fallback)", symbol)
                    return None
            min_required = _min_bars_required(symbol)
            if len(df) < min_required:
                wide_start_utc = end_utc - timedelta(hours=48)
                wide_request = StockBarsRequest(
                    symbol_or_symbols=symbol,
                    timeframe=TimeFrame(5, TimeFrameUnit.Minute),
                    start=wide_start_utc.to_pydatetime(),
                    end=end_utc.to_pydatetime(),
                    limit=effective_limit,
                    feed=config.ALPACA_BARS_FEED,
                )
                bars = get_stock_bars_sip_safe(self.data_client, wide_request)
                if not bars.df.empty:
                    df = bars.df
            if isinstance(df.index, pd.MultiIndex):
                df = df.droplevel("symbol")
            df.columns = [str(c).lower() for c in df.columns]
            # pandas_ta VWAP requires a sorted DatetimeIndex (RangeIndex -> to_period error).
            if isinstance(df.index, pd.DatetimeIndex):
                df = df.sort_index()
            elif "timestamp" in df.columns:
                df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
                df = df.sort_values("timestamp").set_index("timestamp", drop=True)
            else:
                logger.warning("Unexpected bars index for %s: %s", symbol, type(df.index).__name__)
                return None
            return df
        except Exception as e:
            logger.error("Failed to fetch bars for %s: %s", symbol, e)
            return None

    def calculate_indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add VWAP, EMA(9), EMA(21), RSI(14), ATR(14), and 20-bar volume average."""
        try:
            d = df.copy()
            if isinstance(d.index, pd.DatetimeIndex):
                if not d.index.is_monotonic_increasing:
                    d = d.sort_index()
            elif "timestamp" in d.columns:
                d["timestamp"] = pd.to_datetime(d["timestamp"], utc=True)
                d = d.sort_values("timestamp").set_index("timestamp", drop=True)
            else:
                logger.error(
                    "Indicator calculation needs DatetimeIndex or a timestamp column; got index=%s",
                    type(df.index).__name__,
                )
                return df

            # VWAP uses Period conversion internally; tz-aware indexes emit UserWarning.
            if isinstance(d.index, pd.DatetimeIndex) and d.index.tz is not None:
                d.index = d.index.tz_convert("UTC").tz_localize(None)

            d["vwap"] = ta.vwap(d["high"], d["low"], d["close"], d["volume"])
            d["ema9"] = ta.ema(d["close"], length=9)
            d["ema21"] = ta.ema(d["close"], length=21)
            d[f"ema{config.TREND_FILTER_EMA}"] = ta.ema(
                d["close"], length=config.TREND_FILTER_EMA
            )
            d["rsi"] = ta.rsi(d["close"], length=14)
            d["atr"] = ta.atr(d["high"], d["low"], d["close"], length=14)
            d["vol_avg20"] = d["volume"].rolling(window=20).mean()
            return d
        except Exception as e:
            logger.error("Indicator calculation failed: %s", e)
        return df

    def evaluate_signals(
        self, df: pd.DataFrame, sentiment_score: float, symbol: Optional[str] = None
    ) -> Optional[Dict[str, Any]]:
        """Evaluate confluence model on the latest bar.

        Returns a signal dict with direction, confidence, individual signals, and ATR,
        or None if insufficient data.
        """
        min_bars = _min_bars_required(symbol)
        if df is None or len(df) < min_bars:
            return None

        df = self.calculate_indicators(df)
        latest = df.iloc[-1]
        trend_ema_col = f"ema{config.TREND_FILTER_EMA}"
        trend_ema = latest.get(trend_ema_col)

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

        rsi_long_min = float(config.get_config_value(symbol, "rsi_long_min"))
        rsi_short_max = float(config.get_config_value(symbol, "rsi_short_max"))
        volume_multiplier = float(config.get_config_value(symbol, "volume_multiplier"))
        sentiment_threshold = float(config.get_config_value(symbol, "sentiment_threshold"))
        confluence_required = int(config.get_signal_confluence(symbol))
        trade_directions = set(config.get_allowed_trade_directions(symbol))

        use_talib = bool(config.get_config_value(symbol, "use_talib"))
        talib_mode = str(config.get_config_value(symbol, "talib_confirmation_mode")).strip().lower()
        use_talib_adx = use_talib and talib_mode == "adx"
        adx_value: Optional[float]
        talib_adx_pass: bool
        adx_value, talib_adx_pass = _compute_talib_adx(df, symbol)

        confluence_total_slots = config.get_confluence_max_slots(symbol)

        # --- Long: explicit checks (VWAP, EMA cross, RSI, volume, sentiment [, TA-Lib ADX])
        long_vwap = close > vwap
        long_ema_cross = ema9 > ema21
        long_rsi = rsi > rsi_long_min
        long_volume = volume > volume_multiplier * vol_avg
        long_sentiment = sentiment_score > sentiment_threshold

        long_signals: Dict[str, bool] = {
            "vwap": long_vwap,
            "ema_cross": long_ema_cross,
            "rsi": long_rsi,
            "volume": long_volume,
        }
        if config.USE_SENTIMENT:
            long_signals["sentiment"] = long_sentiment
        if use_talib_adx:
            long_signals["talib_adx"] = talib_adx_pass

        long_count = sum(long_signals.values())

        # --- Short
        short_vwap = close < vwap
        short_ema_cross = ema9 < ema21
        short_rsi = rsi < rsi_short_max
        short_volume = volume > volume_multiplier * vol_avg
        short_sentiment = sentiment_score < (1 - sentiment_threshold)

        short_signals: Dict[str, bool] = {
            "vwap": short_vwap,
            "ema_cross": short_ema_cross,
            "rsi": short_rsi,
            "volume": short_volume,
        }
        if config.USE_SENTIMENT:
            short_signals["sentiment"] = short_sentiment
        if use_talib_adx:
            short_signals["talib_adx"] = talib_adx_pass

        short_count = sum(short_signals.values())

        _log_confluence_debug(
            symbol, "long", long_signals, long_count, confluence_total_slots, confluence_required,
            adx_value if use_talib_adx else None, use_talib_adx,
        )
        _log_confluence_debug(
            symbol, "short", short_signals, short_count, confluence_total_slots, confluence_required,
            adx_value if use_talib_adx else None, use_talib_adx,
        )

        signal: Dict[str, Any] = {
            "direction": None,
            "confidence": 0,
            "close": close,
            "vwap": vwap,
            "ema9": ema9,
            "ema21": ema21,
            trend_ema_col: trend_ema,
            "trend_filter_blocked": False,
            "rsi": rsi,
            "volume": volume,
            "vol_avg20": vol_avg,
            "atr": atr,
            "sentiment": sentiment_score,
            "adx": adx_value,
            "confluence_total_slots": confluence_total_slots,
            "confluence_required": confluence_required,
            "long_signals": long_signals,
            "short_signals": short_signals,
        }

        if "long" in trade_directions and long_count >= confluence_required:
            signal["direction"] = "long"
            signal["confidence"] = long_count
        elif "short" in trade_directions and short_count >= confluence_required:
            signal["direction"] = "short"
            signal["confidence"] = short_count
        else:
            signal["confidence"] = max(long_count, short_count)

        if (
            config.TREND_FILTER_ENABLED
            and signal["direction"] is not None
        ):
            if pd.isna(trend_ema):
                logger.warning(
                    "Trend filter: EMA(%d) unavailable (NaN) — blocking %s",
                    config.TREND_FILTER_EMA, signal["direction"],
                )
                signal["direction"] = None
                signal["trend_filter_blocked"] = True
            else:
                direction = signal["direction"]
                if direction == "long" and close < float(trend_ema):
                    logger.info(
                        "Trend filter: blocked long — close=%.4f < EMA(%d)=%.4f",
                        close, config.TREND_FILTER_EMA, float(trend_ema),
                    )
                    signal["direction"] = None
                    signal["trend_filter_blocked"] = True
                elif direction == "short" and close > float(trend_ema):
                    logger.info(
                        "Trend filter: blocked short — close=%.4f > EMA(%d)=%.4f",
                        close, config.TREND_FILTER_EMA, float(trend_ema),
                    )
                    signal["direction"] = None
                    signal["trend_filter_blocked"] = True
                else:
                    logger.info(
                        "Trend filter: passed %s — close=%.4f %s EMA(%d)=%.4f",
                        direction, close, ">" if direction == "long" else "<",
                        config.TREND_FILTER_EMA, float(trend_ema),
                    )
        return signal

    def premarket_scan(self, watchlist: List[str]) -> List[str]:
        """Return symbols whose latest ATR meets ``config.MIN_ATR`` over recent bars.

        The live scheduler evaluates ``config.WATCHLIST`` every five minutes without
        this filter; this method remains for ad-hoc scripts or tooling.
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
                min_atr = config.get_min_atr(symbol)
                if pd.notna(atr) and atr >= min_atr:
                    qualified.append(symbol)
                    logger.info(
                        "Pre-market: %s qualifies — ATR=%.2f", symbol, atr
                    )
                else:
                    logger.info(
                        "Pre-market: %s filtered out — ATR=%.2f (min=%.2f)",
                        symbol, atr if pd.notna(atr) else 0, min_atr,
                    )
            except Exception as e:
                logger.error("Pre-market scan error for %s: %s", symbol, e)
        return qualified
