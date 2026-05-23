"""Shared OHLCV indicator helpers (causal — use closed bars only)."""

from __future__ import annotations

import pandas as pd
from ta.momentum import RSIIndicator
from ta.trend import ADXIndicator, EMAIndicator
from ta.volatility import AverageTrueRange, BollingerBands


def col(df: pd.DataFrame, name: str) -> pd.Series:
    colmap = {str(c).lower(): c for c in df.columns}
    return df[colmap[name]].astype(float)


def ema(close: pd.Series, window: int) -> pd.Series:
    return EMAIndicator(close=close, window=window).ema_indicator()


def atr(high: pd.Series, low: pd.Series, close: pd.Series, window: int = 14) -> pd.Series:
    return AverageTrueRange(high=high, low=low, close=close, window=window).average_true_range()


def adx(high: pd.Series, low: pd.Series, close: pd.Series, window: int = 14) -> pd.Series:
    return ADXIndicator(high=high, low=low, close=close, window=window).adx()


def rsi(close: pd.Series, window: int = 14) -> pd.Series:
    return RSIIndicator(close=close, window=window).rsi()


def bollinger_bands(
    close: pd.Series,
    window: int = 20,
    window_dev: float = 2.0,
) -> pd.DataFrame:
    bb = BollingerBands(close=close, window=window, window_dev=window_dev)
    return pd.DataFrame(
        {
            "bb_upper": bb.bollinger_hband(),
            "bb_middle": bb.bollinger_mavg(),
            "bb_lower": bb.bollinger_lband(),
        },
        index=close.index,
    )


def keltner_channel(
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    *,
    ema_window: int = 20,
    atr_window: int = 20,
    atr_multiple: float = 1.5,
) -> pd.DataFrame:
    middle = ema(close, ema_window)
    atr_s = atr(high, low, close, atr_window)
    width = float(atr_multiple) * atr_s
    return pd.DataFrame(
        {
            "kc_upper": middle + width,
            "kc_middle": middle,
            "kc_lower": middle - width,
            "kc_atr": atr_s,
        },
        index=close.index,
    )


def donchian_channel(
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    period: int,
    *,
    use_close: bool = True,
) -> pd.DataFrame:
    """Prior-bar Donchian channel; current bar is excluded from rolling extrema."""
    window = max(1, int(period))
    upper_source = close if use_close else high
    lower_source = close if use_close else low
    upper = upper_source.rolling(window, min_periods=window).max().shift(1)
    lower = lower_source.rolling(window, min_periods=window).min().shift(1)
    return pd.DataFrame(
        {
            "donchian_high": upper,
            "donchian_low": lower,
            "donchian_mid": (upper + lower) / 2.0,
        },
        index=close.index,
    )


def rolling_vwap_24h(df: pd.DataFrame) -> pd.Series:
    """Rolling 24h VWAP on intraday bars (crypto default)."""
    c = col(df, "close")
    v = col(df, "volume")
    pv = (c * v).rolling(288, min_periods=1).sum()
    vol = v.rolling(288, min_periods=1).sum()
    return pv / vol.replace(0, float("nan"))


def z_score(close: pd.Series, window: int = 20) -> pd.Series:
    ma = close.rolling(window, min_periods=window).mean()
    std = close.rolling(window, min_periods=window).std(ddof=0)
    return (close - ma) / std.replace(0, float("nan"))


def resample_ohlcv(df: pd.DataFrame, rule: str) -> pd.DataFrame:
    if df is None or df.empty:
        return pd.DataFrame()
    open_ = col(df, "open").resample(rule).first()
    high = col(df, "high").resample(rule).max()
    low = col(df, "low").resample(rule).min()
    close = col(df, "close").resample(rule).last()
    volume = col(df, "volume").resample(rule).sum()
    out = pd.DataFrame({"open": open_, "high": high, "low": low, "close": close, "volume": volume})
    return out.dropna(how="any")


def bars_through_index(df: pd.DataFrame, end_pos: int) -> pd.DataFrame:
    """Inclusive positional slice — only bars strictly available at ``end_pos``."""
    if df is None or len(df) == 0:
        return pd.DataFrame()
    end_pos = max(0, min(int(end_pos), len(df) - 1))
    return df.iloc[: end_pos + 1].copy()
