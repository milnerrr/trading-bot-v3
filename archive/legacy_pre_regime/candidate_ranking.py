"""Composite scoring and conviction sizing for best-of-watchlist ranking."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Set, Tuple

import config

if TYPE_CHECKING:
    from sentiment import SentimentAnalyzer
    from signal_engine import SignalEngine


@dataclass(frozen=True)
class RankedCandidate:
    symbol: str
    sentiment: float
    signal: Dict[str, Any]
    composite_score: float
    tie_break_reward_usd: float
    position_size_pct: float


def clipped_volume_ratio(signal: Dict[str, Any]) -> float:
    vol_avg = signal.get("vol_avg20")
    volume = float(signal["volume"])
    if vol_avg is None:
        return 1.0
    try:
        denom = float(vol_avg)
    except (TypeError, ValueError):
        return 1.0
    if math.isnan(denom):
        return 1.0
    if denom <= 0:
        return 1.0
    r = volume / denom
    cap = float(config.VOL_RATIO_SCORE_CAP)
    return min(max(r, 0.0), cap)


def atr_adjusted_expected_r_multiple(symbol: Optional[str], atr: float) -> float:
    target_m = float(config.get_target_atr_mult(symbol))
    stop_m = float(config.get_stop_atr_mult(symbol))
    if stop_m <= 0:
        return 0.0
    base_r = target_m / stop_m
    min_atr = float(config.get_min_atr(symbol))
    ref = max(min_atr, float(config.REF_ATR_FLOOR))
    atr_f = max(float(atr), float(config.REF_ATR_FLOOR))
    scale = atr_f / ref
    return base_r * scale


def composite_score(symbol: Optional[str], signal: Dict[str, Any], sentiment: float) -> float:
    slots = int(signal["confluence_total_slots"])
    conf = int(signal["confidence"])
    vol_r = clipped_volume_ratio(signal)
    atr = float(signal["atr"])
    r_term = atr_adjusted_expected_r_multiple(symbol, atr)
    return (
        config.SCORE_WEIGHT_CONFLUENCE * float(conf)
        + config.SCORE_WEIGHT_SENTIMENT * float(sentiment)
        + config.SCORE_WEIGHT_ATR_ADJ_R * r_term
        + config.SCORE_WEIGHT_VOLUME_RATIO * vol_r
    )


def conviction_tier_pct(
    symbol: Optional[str],
    confidence: int,
    confluence_total_slots: int,
    sentiment_score: float,
) -> Optional[float]:
    """Return position fraction of CAPITAL_USD, or None if confidence is not near-max tiers."""
    if confidence == confluence_total_slots:
        base = float(config.POSITION_SIZE_CONFLUENCE_FULL)
    elif confidence == confluence_total_slots - 1:
        base = float(config.POSITION_SIZE_CONFLUENCE_NEAR)
    else:
        return None

    pct = base
    if sentiment_score > float(config.SENTIMENT_SIZE_BONUS_THRESHOLD):
        pct += float(config.SENTIMENT_SIZE_BONUS_PCT)

    ticker_cap = float(config.get_position_size_pct(symbol))
    pct = min(pct, float(config.MAX_POSITION_SIZE), ticker_cap)
    return pct


def tie_break_reward_usd(symbol: Optional[str], signal: Dict[str, Any], position_size_pct: float) -> float:
    atr = float(signal["atr"])
    tgt = float(config.get_target_atr_mult(symbol))
    price = float(signal["close"])
    if price <= 0:
        return 0.0
    qty = round(float(config.CAPITAL_USD) * position_size_pct / price, 2)
    return atr * tgt * qty


def build_ranked_candidate(
    symbol: str,
    sentiment: float,
    signal: Dict[str, Any],
) -> Optional[RankedCandidate]:
    if signal.get("direction") is None:
        return None
    slots = int(signal["confluence_total_slots"])
    conf = int(signal["confidence"])
    atr = float(signal["atr"])
    if atr < float(config.get_min_atr(symbol)):
        return None
    pct = conviction_tier_pct(symbol, conf, slots, sentiment)
    if pct is None:
        return None
    score = composite_score(symbol, signal, sentiment)
    tie = tie_break_reward_usd(symbol, signal, pct)
    return RankedCandidate(
        symbol=symbol,
        sentiment=sentiment,
        signal=signal,
        composite_score=score,
        tie_break_reward_usd=tie,
        position_size_pct=pct,
    )


def recalculate_tie_break_for_capital(c: RankedCandidate, capital: float) -> RankedCandidate:
    """Same candidate with tie-break recomputed vs ``capital`` (backtests may differ from ``CAPITAL_USD``)."""
    price = float(c.signal["close"])
    qty = round(float(capital) * c.position_size_pct / price, 2)
    atr = float(c.signal["atr"])
    tgt = float(config.get_target_atr_mult(c.symbol))
    tie = atr * tgt * qty
    return RankedCandidate(
        symbol=c.symbol,
        sentiment=c.sentiment,
        signal=c.signal,
        composite_score=c.composite_score,
        tie_break_reward_usd=tie,
        position_size_pct=c.position_size_pct,
    )


def pick_best(candidates: List[RankedCandidate]) -> Optional[RankedCandidate]:
    if not candidates:
        return None
    candidates = sorted(candidates, key=lambda c: (-c.composite_score, -c.tie_break_reward_usd))
    return candidates[0]


def collect_flat_candidates(
    watchlist: List[str],
    held: Set[str],
    signal_engine: "SignalEngine",
    sentiment_analyzer: "SentimentAnalyzer",
    skip_symbols: Optional[Set[str]] = None,
) -> Tuple[List[RankedCandidate], List[Tuple[str, str]]]:
    """Evaluate watchlist symbols not in ``held``. Returns (candidates, skip_log_rows)."""
    out: List[RankedCandidate] = []
    skip_rows: List[Tuple[str, str]] = []

    ski = skip_symbols or set()

    for symbol in watchlist:
        if symbol in held or symbol in ski:
            continue
        try:
            if config.USE_SENTIMENT:
                sentiment_score = sentiment_analyzer.get_sentiment(symbol)
            else:
                sentiment_score = float(config.SENTIMENT_NEUTRAL_SCORE)

            df = signal_engine.fetch_bars(symbol, limit=100)
            if df is None:
                skip_rows.append((symbol, "No market bars returned"))
                continue

            sig = signal_engine.evaluate_signals(df, sentiment_score, symbol=symbol)
            if sig is None:
                skip_rows.append((symbol, "Insufficient indicator data"))
                continue

            cand = build_ranked_candidate(symbol, sentiment_score, sig)
            if cand is None:
                skip_rows.append((symbol, "Below ranker gates (confluence tiers / ATR / direction)"))
                continue
            out.append(cand)
        except Exception as exc:  # noqa: BLE001
            skip_rows.append((symbol, f"Error: {type(exc).__name__}"))

    return out, skip_rows


def score_symbol_signal(
    symbol: str,
    signal_engine: "SignalEngine",
    sentiment_analyzer: "SentimentAnalyzer",
) -> Tuple[Optional[Dict[str, Any]], float, Optional[str]]:
    """Return ``(signal, sentiment, skip_reason)`` for an open-position rescore."""
    try:
        if config.USE_SENTIMENT:
            sentiment_score = sentiment_analyzer.get_sentiment(symbol)
        else:
            sentiment_score = float(config.SENTIMENT_NEUTRAL_SCORE)

        df = signal_engine.fetch_bars(symbol, limit=100)
        if df is None:
            return None, sentiment_score, "No market bars returned"
        sig = signal_engine.evaluate_signals(df, sentiment_score, symbol=symbol)
        if sig is None:
            return None, sentiment_score, "Insufficient indicator data"
        return sig, sentiment_score, None
    except Exception as exc:  # noqa: BLE001
        return None, float(config.SENTIMENT_NEUTRAL_SCORE), f"Error: {type(exc).__name__}"
