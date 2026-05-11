"""Pure functions: OHLCV → HMM input features (rolling z-score standardisation)."""

from __future__ import annotations

import numpy as np
import pandas as pd
from ta.momentum import RSIIndicator
from ta.trend import ADXIndicator, SMAIndicator
from ta.volatility import AverageTrueRange


def _align_log_returns(close: pd.Series) -> pd.Series:
    return np.log(close / close.shift(1)).rename("log_ret_1")


def _rolling_vol_ratio(log_ret: pd.Series, short: int = 5, long: int = 20) -> pd.Series:
    s = log_ret.rolling(short).std()
    ell = log_ret.rolling(long).std()
    ratio = s / ell.replace(0.0, np.nan)
    return ratio.replace([np.inf, -np.inf], np.nan).rename("vol_ratio_5_20")


def _volume_zscore(volume: pd.Series, window: int = 50) -> pd.Series:
    m = volume.rolling(window).mean()
    s = volume.rolling(window).std().replace(0.0, np.nan)
    return ((volume - m) / s).rename("volume_z_50")


def _rolling_slope(y: pd.Series, window: int) -> pd.Series:
    """Slope of least-squares line over the last ``window`` points (inclusive)."""

    def slope(arr: np.ndarray) -> float:
        if len(arr) < window or np.any(~np.isfinite(arr)):
            return np.nan
        x = np.arange(len(arr), dtype=float)
        return float(np.polyfit(x, arr.astype(float), 1)[0])

    return y.rolling(window).apply(slope, raw=True).rename(f"slope_{window}")


def _sma_slope_close(close: pd.Series, sma_period: int = 50, slope_window: int = 10) -> pd.Series:
    sma = SMAIndicator(close=close, window=sma_period).sma_indicator()
    return _rolling_slope(sma, slope_window).rename(f"close_sma{sma_period}_slope_{slope_window}")


def _volume_sma10_slope(volume: pd.Series) -> pd.Series:
    sma10 = SMAIndicator(close=volume, window=10).sma_indicator()
    return _rolling_slope(sma10, 10).rename("volume_sma10_slope_10")


def _dist_sma200_pct(close: pd.Series, period: int = 200) -> pd.Series:
    sma = SMAIndicator(close=close, window=period).sma_indicator()
    return ((close - sma) / close.replace(0.0, np.nan)).rename(f"dist_sma{period}_pct")


def _roc(close: pd.Series, period: int) -> pd.Series:
    return (close / close.shift(period) - 1.0).rename(f"roc_{period}")


def compute_raw_hmm_features(ohlcv: pd.DataFrame) -> pd.DataFrame:
    """Build non-standardised feature columns from OHLCV.

    Expects columns **open, high, low, close, volume** (case-insensitive).
    """
    colmap = {str(c).lower(): c for c in ohlcv.columns}
    for need in ("open", "high", "low", "close", "volume"):
        if need not in colmap:
            raise KeyError(f"OHLCV must include column {need!r}; got {list(ohlcv.columns)}")

    o = ohlcv[colmap["open"]].astype(float)
    h = ohlcv[colmap["high"]].astype(float)
    low = ohlcv[colmap["low"]].astype(float)
    c = ohlcv[colmap["close"]].astype(float)
    v = ohlcv[colmap["volume"]].astype(float)

    log_ret_1 = _align_log_returns(c)
    feats = pd.DataFrame(index=ohlcv.index)
    feats["log_ret_1"] = log_ret_1
    feats["log_ret_5"] = np.log(c / c.shift(5))
    feats["log_ret_20"] = np.log(c / c.shift(20))
    feats["realized_vol_20"] = log_ret_1.rolling(20).std()
    feats["vol_ratio_5_20"] = _rolling_vol_ratio(log_ret_1, 5, 20)
    feats["volume_z_50"] = _volume_zscore(v, 50)
    feats["volume_sma10_slope_10"] = _volume_sma10_slope(v)
    feats["adx_14"] = ADXIndicator(high=h, low=low, close=c, window=14).adx()
    feats["close_sma50_slope_10"] = _sma_slope_close(c, 50, 10)
    rsi14 = RSIIndicator(close=c, window=14).rsi()
    feats["rsi_14"] = rsi14
    feats["dist_sma200_pct"] = _dist_sma200_pct(c, 200)
    feats["roc_10"] = _roc(c, 10)
    feats["roc_20"] = _roc(c, 20)
    atr = AverageTrueRange(high=h, low=low, close=c, window=14).average_true_range()
    feats["norm_atr_14"] = atr / c.replace(0.0, np.nan)

    return feats


def compute_raw_hmm_features_gaussian_subset(ohlcv: pd.DataFrame) -> pd.DataFrame:
    """Return-heavy / vol-shaped columns only (Gaussian HMM friendlier than bounded RSI/ADX)."""
    full = compute_raw_hmm_features(ohlcv)
    keep = [
        "log_ret_1",
        "log_ret_5",
        "log_ret_20",
        "realized_vol_20",
        "vol_ratio_5_20",
        "norm_atr_14",
    ]
    return full[[c for c in keep if c in full.columns]]


def standardize_rolling_zscore(
    features: pd.DataFrame,
    window: int = 252,
    min_periods: int | None = None,
) -> pd.DataFrame:
    """Apply per-column rolling z-score: (x - mu_t) / sigma_t using only past/current window."""
    mp = min_periods or max(window // 2, 20)
    out = pd.DataFrame(index=features.index)
    for col in features.columns:
        roll = features[col].rolling(window=window, min_periods=mp)
        m = roll.mean()
        s = roll.std().replace(0.0, np.nan)
        out[col] = (features[col] - m) / s
    return out


def build_hmm_feature_matrix(
    ohlcv: pd.DataFrame,
    zscore_window: int = 252,
    *,
    feature_engine_mode: str | None = None,
) -> tuple[pd.DataFrame, pd.Series]:
    """Return ``(Z, log_ret_1)`` with aligned indices.

    ``Z`` applies a single 252-bar rolling z-score to every raw feature (including
    multi-horizon log returns). ``log_ret_1`` is the raw one-period log return for
    labelling states by historical mean return (not fed to the HMM).

    ``feature_engine_mode``: ``\"full\"`` (default) or ``\"gaussian_subset\"`` (see config ``HMM.feature_engine_mode``).
    """
    from config import HMM as _HMM_CFG

    mode = feature_engine_mode if feature_engine_mode is not None else getattr(_HMM_CFG, "feature_engine_mode", "full")
    if mode == "gaussian_subset":
        raw = compute_raw_hmm_features_gaussian_subset(ohlcv)
    else:
        raw = compute_raw_hmm_features(ohlcv)
    log_ret_1 = raw["log_ret_1"].copy()
    Z = standardize_rolling_zscore(raw, window=zscore_window)
    return Z, log_ret_1


def dropna_features_and_return(
    Z: pd.DataFrame, log_ret_1: pd.Series
) -> tuple[pd.DataFrame, pd.Series]:
    """Drop rows with NaN in either features or return."""
    aligned = Z.join(log_ret_1.rename("log_ret_1_align"))
    clean = aligned.dropna()
    return clean.drop(columns=["log_ret_1_align"]), clean["log_ret_1_align"]
