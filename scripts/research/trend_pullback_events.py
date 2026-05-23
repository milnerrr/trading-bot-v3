"""Trend pullback continuation event detectors (Agent 4)."""

from __future__ import annotations

from typing import Dict, List

import pandas as pd

from core.fast_regime import FastRegimeName


def _hit(**kwargs) -> Dict[str, object]:
    pk_parts = [f"{k}={v}" for k, v in sorted(kwargs.items()) if k not in ("param_key",)]
    out = dict(kwargs)
    out["param_key"] = "|".join(pk_parts)
    return out


def _bull_trend(feats: pd.DataFrame, i: int) -> bool:
    return str(feats["fast_regime"].iloc[i]) == FastRegimeName.BULL_TREND.value


def detect_bull_ema21_touch(feats: pd.DataFrame, i: int) -> List[Dict[str, object]]:
    if not _bull_trend(feats, i):
        return []
    hits = []
    atr_i = float(feats["atr"].iloc[i])
    close_i = float(feats["close"].iloc[i])
    ema21_i = float(feats["ema21"].iloc[i])
    ema50_i = float(feats["ema50"].iloc[i])
    if close_i <= ema50_i or atr_i <= 0:
        return hits
    dist = abs(close_i - ema21_i)
    for mult, label in ((0.25, "0.25atr"), (0.50, "0.50atr")):
        if dist <= mult * atr_i:
            hits.append(_hit(pullback_def=label, anchor="ema21", event_subtype="bull_ema21_touch"))
    return hits


def detect_bull_vwap_touch(feats: pd.DataFrame, i: int) -> List[Dict[str, object]]:
    if not _bull_trend(feats, i):
        return []
    hits = []
    atr_i = float(feats["atr"].iloc[i])
    close_i = float(feats["close"].iloc[i])
    vwap_i = float(feats["vwap"].iloc[i])
    ema50_i = float(feats["ema50"].iloc[i])
    if close_i <= ema50_i or atr_i <= 0:
        return hits
    dist = abs(close_i - vwap_i)
    for mult, label in ((0.25, "0.25atr"), (0.50, "0.50atr")):
        if dist <= mult * atr_i:
            hits.append(_hit(pullback_def=label, anchor="vwap", event_subtype="bull_vwap_touch"))
    return hits


def detect_ema50_touch_ema21_green(feats: pd.DataFrame, i: int) -> List[Dict[str, object]]:
    close_i = float(feats["close"].iloc[i])
    open_i = float(feats["open"].iloc[i])
    ema21_i = float(feats["ema21"].iloc[i])
    ema50_i = float(feats["ema50"].iloc[i])
    low_i = float(feats["low"].iloc[i])
    if close_i <= ema50_i:
        return []
    if low_i <= ema21_i and close_i > ema21_i and close_i > open_i:
        return [_hit(event_subtype="above_ema50_touch_ema21_green")]
    return []


def detect_vwap_atr_reclaim(feats: pd.DataFrame, i: int) -> List[Dict[str, object]]:
    hits = []
    close_i = float(feats["close"].iloc[i])
    vwap_i = float(feats["vwap"].iloc[i])
    atr_i = float(feats["atr"].iloc[i])
    close_prev = float(feats["close"].iloc[i - 1])
    if close_i <= vwap_i or atr_i <= 0:
        return hits
    for mult, label in ((0.25, "0.25atr"), (0.50, "0.50atr")):
        if abs(close_prev - vwap_i) <= mult * atr_i and close_i > vwap_i:
            hits.append(_hit(pullback_def=label, anchor="vwap", event_subtype="vwap_atr_reclaim"))
    return hits


def detect_rsi_reset_turn_up(feats: pd.DataFrame, i: int) -> List[Dict[str, object]]:
    if not _bull_trend(feats, i):
        return []
    rsi_prev = float(feats["rsi"].iloc[i - 1])
    rsi_i = float(feats["rsi"].iloc[i])
    if 40 <= rsi_prev <= 55 and rsi_i > rsi_prev:
        return [_hit(event_subtype="rsi_reset_turn_up")]
    return []


def detect_three_bar_pullback_bullish(feats: pd.DataFrame, i: int) -> List[Dict[str, object]]:
    if i < 3:
        return []
    c0, c1, c2 = [float(feats["close"].iloc[i - k]) for k in (3, 2, 1)]
    c_i = float(feats["close"].iloc[i])
    o_i = float(feats["open"].iloc[i])
    if c0 > c1 > c2 and c_i > o_i:
        return [_hit(event_subtype="three_bar_pullback_bullish")]
    return []


def detect_close_below_reclaim_ema21(feats: pd.DataFrame, i: int) -> List[Dict[str, object]]:
    c_prev = float(feats["close"].iloc[i - 1])
    ema21_prev = float(feats["ema21"].iloc[i - 1])
    close_i = float(feats["close"].iloc[i])
    ema21_i = float(feats["ema21"].iloc[i])
    if c_prev < ema21_prev and close_i > ema21_i:
        return [_hit(pullback_def="close_below_reclaim", anchor="ema21", event_subtype="ema21_reclaim")]
    return []


def detect_close_below_reclaim_vwap(feats: pd.DataFrame, i: int) -> List[Dict[str, object]]:
    c_prev = float(feats["close"].iloc[i - 1])
    vwap_prev = float(feats["vwap"].iloc[i - 1])
    close_i = float(feats["close"].iloc[i])
    vwap_i = float(feats["vwap"].iloc[i])
    if c_prev < vwap_prev and close_i > vwap_i:
        return [_hit(pullback_def="close_below_reclaim", anchor="vwap", event_subtype="vwap_reclaim")]
    return []


def detect_ema_cross_breakout_baseline(feats: pd.DataFrame, i: int) -> List[Dict[str, object]]:
    """Baseline: EMA9/21 cross up with price above EMA50 (matches live ema_momentum entry style)."""
    if i < 2:
        return []
    e9_prev, e9_i = float(feats["ema9"].iloc[i - 1]), float(feats["ema9"].iloc[i])
    e21_prev, e21_i = float(feats["ema21"].iloc[i - 1]), float(feats["ema21"].iloc[i])
    close_i = float(feats["close"].iloc[i])
    ema50_i = float(feats["ema50"].iloc[i])
    if e9_prev <= e21_prev and e9_i > e21_i and close_i > ema50_i:
        return [_hit(event_subtype="ema_cross_breakout", is_baseline=True)]
    return []


def detect_nbar_high_breakout_baseline(feats: pd.DataFrame, i: int) -> List[Dict[str, object]]:
    hits = []
    close_i = float(feats["close"].iloc[i])
    for n in (12, 24, 48):
        if i < n:
            continue
        prior_high = float(feats["high"].iloc[i - n: i].max())
        if close_i > prior_high:
            hits.append(
                _hit(lookback_bars=n, event_subtype="nbar_high_breakout", is_baseline=True),
            )
    return hits


PULLBACK_DETECTORS = [
    ("bull_ema21_touch", detect_bull_ema21_touch),
    ("bull_vwap_touch", detect_bull_vwap_touch),
    ("ema50_touch_ema21_green", detect_ema50_touch_ema21_green),
    ("vwap_atr_reclaim", detect_vwap_atr_reclaim),
    ("rsi_reset_turn_up", detect_rsi_reset_turn_up),
    ("three_bar_pullback_bullish", detect_three_bar_pullback_bullish),
    ("ema21_close_reclaim", detect_close_below_reclaim_ema21),
    ("vwap_close_reclaim", detect_close_below_reclaim_vwap),
    ("ema_cross_breakout", detect_ema_cross_breakout_baseline),
    ("nbar_high_breakout", detect_nbar_high_breakout_baseline),
]

PULLBACK_SUMMARY_KEYS = [
    "window_id",
    "window_kind",
    "event_type",
    "event_subtype",
    "pullback_def",
    "anchor",
    "lookback_bars",
    "horizon_bars",
    "is_baseline",
    "fast_regime",
    "ema50_slope_bucket",
    "vwap_slope_bucket",
    "atr_expansion_bucket",
    "pullback_depth_bucket",
    "volume_pct_bucket",
]
