"""Structured verbose logging for backtest signal / confluence evaluation (backtests only)."""

from __future__ import annotations

import logging
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

import config

logger = logging.getLogger(__name__)

# Reject reason tokens (grep-friendly, stable)
REJECT_NONE = "none"
REJECT_MISSING_INDICATOR_DATA = "missing_indicator_data"
REJECT_INSUFFICIENT_CONFLUENCE = "insufficient_confluence"
REJECT_TREND_FILTER = "trend_filter_blocked"
REJECT_ATR_BELOW_THRESHOLD = "atr_below_threshold"
REJECT_PDT = "pdt_limit_reached"
REJECT_DAILY_CAP = "daily_trade_cap"
REJECT_POSITION_OPEN = "position_already_open"
REJECT_SUPERSEDED = "superseded_by_opposite_side"
REJECT_TRADE_DIRECTION_DISABLED = "trade_direction_disabled"
REJECT_RANKER_GATE = "ranker_gate_tier_or_composite_floor"


def _fmt_ts(t: Any) -> str:
    if hasattr(t, "isoformat"):
        try:
            return pd.Timestamp(t).isoformat()
        except Exception:
            return str(t)
    return str(t)


def _bool_str(x: bool) -> str:
    return "true" if x else "false"


def _vol_ratio(volume: float, vol_avg: Any) -> float:
    try:
        if vol_avg is None or (isinstance(vol_avg, float) and pd.isna(vol_avg)) or float(vol_avg) == 0:
            return 0.0
        return float(volume) / float(vol_avg)
    except (TypeError, ValueError):
        return 0.0


def extract_side_flags(signals: Dict[str, bool]) -> Tuple[bool, bool, bool, bool, bool]:
    """Map engine signals to diagnostic flags (directional = vwap AND ema_cross)."""
    vwap = bool(signals.get("vwap"))
    ema = bool(signals.get("ema_cross"))
    directional = vwap and ema
    rsi = bool(signals.get("rsi"))
    vol = bool(signals.get("volume"))
    if not config.USE_SENTIMENT:
        sent = True  # gate omitted — not evaluated
    else:
        sent = bool(signals.get("sentiment"))
    talib_adx = bool(signals.get("talib_adx"))
    return rsi, vol, sent, directional, talib_adx


def format_signal_check_minimal(ts: Any, ticker: str, reject_reason: str) -> str:
    """When signal evaluation is skipped (position open, PDT, daily cap)."""
    return (
        f"[SignalCheck] ts={_fmt_ts(ts)} ticker={ticker} dir=na close=n/a atr=n/a rsi=n/a "
        f"sentiment=n/a vol_mult=n/a vol_cfg_mult=n/a adx=n/a "
        f"signal_rsi=n/a signal_volume=n/a signal_sentiment=n/a signal_atr=n/a "
        f"signal_directional=n/a signal_talib_adx=n/a passed=n/a required=n/a "
        f"decision=REJECT reject_reason={reject_reason}"
    )


def format_signal_check_line(
    *,
    ts: Any,
    ticker: str,
    direction: str,
    close: float,
    atr: float,
    rsi_val: float,
    sentiment: float,
    vol_ratio: float,
    adx: Optional[float],
    signal_rsi: bool,
    signal_volume: bool,
    signal_sentiment: bool,
    signal_atr: bool,
    signal_directional: bool,
    signal_talib_adx: bool,
    passed: int,
    required: int,
    decision: str,
    reject_reason: str,
    volume_multiplier: float,
) -> str:
    """Single-line key=value format for grep."""
    adx_s = f"{float(adx):.4f}" if adx is not None and pd.notna(adx) else "n/a"
    return (
        f"[SignalCheck] ts={_fmt_ts(ts)} ticker={ticker} dir={direction} "
        f"close={close:.4f} atr={atr:.4f} rsi={rsi_val:.2f} sentiment={sentiment:.4f} "
        f"vol_mult={vol_ratio:.4f} vol_cfg_mult={volume_multiplier:.4f} adx={adx_s} "
        f"signal_rsi={_bool_str(signal_rsi)} signal_volume={_bool_str(signal_volume)} "
        f"signal_sentiment={_bool_str(signal_sentiment)} signal_atr={_bool_str(signal_atr)} "
        f"signal_directional={_bool_str(signal_directional)} "
        f"signal_talib_adx={_bool_str(signal_talib_adx)} "
        f"passed={passed} required={required} decision={decision} "
        f"reject_reason={reject_reason}"
    )


@dataclass
class TickerSignalDiagnostics:
    """Aggregates for one backtest run / one ticker."""

    rows_logged: int = 0
    bars_evaluated: int = 0
    bars_missing_signal: int = 0
    entries: int = 0
    bar_outcome_reasons: Counter = field(default_factory=Counter)
    passed_sum_max_side: float = 0.0
    passed_count_samples: int = 0
    one_short_of_entry: int = 0
    accepted_exactly_required: int = 0
    accepted_exceeded_required: int = 0
    long_rows: int = 0
    short_rows: int = 0
    long_signal_true_counts: Counter = field(default_factory=Counter)
    short_signal_true_counts: Counter = field(default_factory=Counter)

    def record_row_components(
        self,
        direction: str,
        rsi: bool,
        volume: bool,
        sentiment: bool,
        directional: bool,
        atr_gate: bool,
        talib_adx: bool,
    ) -> None:
        keys = ("rsi", "volume", "sentiment", "directional", "atr_gate", "talib_adx")
        vals = (rsi, volume, sentiment, directional, atr_gate, talib_adx)
        target = self.long_signal_true_counts if direction == "long" else self.short_signal_true_counts
        if direction == "long":
            self.long_rows += 1
        else:
            self.short_rows += 1
        for k, v in zip(keys, vals):
            if v:
                target[k] += 1


class BacktestSignalDiagnostics:
    """Verbose [SignalCheck] logging with per-ticker row cap and end-of-run summaries."""

    def __init__(self, enabled: bool, max_rows_per_ticker: int) -> None:
        self.enabled = enabled
        self.max_rows_per_ticker = max(0, int(max_rows_per_ticker))
        self.by_ticker: Dict[str, TickerSignalDiagnostics] = defaultdict(TickerSignalDiagnostics)

    def _can_log(self, symbol: str) -> bool:
        if not self.enabled:
            return False
        return self.by_ticker[symbol].rows_logged < self.max_rows_per_ticker

    def _bump_row(self, symbol: str) -> None:
        self.by_ticker[symbol].rows_logged += 1

    def log_line(self, symbol: str, line: str) -> None:
        if not self._can_log(symbol):
            return
        logger.info("%s", line)
        self._bump_row(symbol)

    def record_bar_outcome(self, symbol: str, reason: str) -> None:
        self.by_ticker[symbol].bar_outcome_reasons[reason] += 1

    def record_entry_accept(
        self,
        symbol: str,
        passed: int,
        required: int,
    ) -> None:
        st = self.by_ticker[symbol]
        st.entries += 1
        if passed == required:
            st.accepted_exactly_required += 1
        elif passed > required:
            st.accepted_exceeded_required += 1

    def record_eval_stats(
        self,
        symbol: str,
        signal: Optional[Dict[str, Any]],
    ) -> None:
        st = self.by_ticker[symbol]
        st.bars_evaluated += 1
        if signal is None:
            st.bars_missing_signal += 1
            return
        required = int(signal.get("confluence_required", config.SIGNAL_CONFLUENCE))
        lc = sum(signal["long_signals"].values())
        sc = sum(signal["short_signals"].values())
        mx = max(lc, sc)
        st.passed_sum_max_side += float(mx)
        st.passed_count_samples += 1
        if mx == required - 1:
            st.one_short_of_entry += 1

    def to_dict(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {
            "enabled": self.enabled,
            "max_rows_per_ticker": self.max_rows_per_ticker,
            "tickers": {},
        }
        keys = ("rsi", "volume", "sentiment", "directional", "atr_gate", "talib_adx")
        for sym, st in self.by_ticker.items():
            avg_passed = (
                st.passed_sum_max_side / st.passed_count_samples
                if st.passed_count_samples
                else 0.0
            )
            long_rates = {
                k: st.long_signal_true_counts.get(k, 0) / max(st.long_rows, 1) for k in keys
            }
            short_rates = {
                k: st.short_signal_true_counts.get(k, 0) / max(st.short_rows, 1) for k in keys
            }
            out["tickers"][sym] = {
                "diagnostic_rows_logged": st.rows_logged,
                "bars_evaluated": st.bars_evaluated,
                "bars_missing_signal": st.bars_missing_signal,
                "entries_opened": st.entries,
                "total_no_entry_outcomes": sum(st.bar_outcome_reasons.values()),
                "bar_outcome_rejection_counts": dict(st.bar_outcome_reasons),
                "average_max_side_passed_signals": round(avg_passed, 4),
                "one_short_of_entry_bars": st.one_short_of_entry,
                "accepted_exactly_required": st.accepted_exactly_required,
                "accepted_exceeded_required": st.accepted_exceeded_required,
                "long_diagnostic_rows": st.long_rows,
                "short_diagnostic_rows": st.short_rows,
                "signal_pass_rate_long": long_rates,
                "signal_pass_rate_short": short_rates,
            }
        return out


def merge_diagnostic_dicts(dicts: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Merge per-symbol diagnostic summaries from multiple `run()` calls (watchlist)."""
    portfolio = Counter()
    total_entries = 0
    total_bars = 0
    total_rows = 0
    one_short = 0
    exact = 0
    exceeded = 0
    passed_weighted = 0.0
    passed_samples = 0
    long_pass_totals: Counter = Counter()
    short_pass_totals: Counter = Counter()
    long_rows_p = 0
    short_rows_p = 0

    for d in dicts:
        tickers = d.get("tickers") or {}
        for _sym, t in tickers.items():
            total_rows += int(t.get("diagnostic_rows_logged", 0))
            total_bars += int(t.get("bars_evaluated", 0))
            total_entries += int(t.get("entries_opened", 0))
            one_short += int(t.get("one_short_of_entry_bars", 0))
            exact += int(t.get("accepted_exactly_required", 0))
            exceeded += int(t.get("accepted_exceeded_required", 0))
            avg = float(t.get("average_max_side_passed_signals", 0))
            n = int(t.get("bars_evaluated", 0)) - int(t.get("bars_missing_signal", 0))
            if n > 0:
                passed_weighted += avg * n
                passed_samples += n
            for k, v in (t.get("bar_outcome_rejection_counts") or {}).items():
                portfolio[k] += int(v)
            lr = int(t.get("long_diagnostic_rows", 0))
            sr = int(t.get("short_diagnostic_rows", 0))
            long_rows_p += lr
            short_rows_p += sr
            for kk in ("rsi", "volume", "sentiment", "directional", "atr_gate", "talib_adx"):
                long_pass_totals[kk] += int(
                    round(float((t.get("signal_pass_rate_long") or {}).get(kk, 0)) * lr)
                )
                short_pass_totals[kk] += int(
                    round(float((t.get("signal_pass_rate_short") or {}).get(kk, 0)) * sr)
                )

    keys = ("rsi", "volume", "sentiment", "directional", "atr_gate", "talib_adx")
    avg_port = passed_weighted / passed_samples if passed_samples else 0.0
    return {
        "portfolio_bar_outcome_rejection_counts": dict(portfolio),
        "portfolio_entries_opened": total_entries,
        "portfolio_bars_evaluated": total_bars,
        "portfolio_diagnostic_rows_logged": total_rows,
        "portfolio_one_short_of_entry_bars": one_short,
        "portfolio_accepted_exactly_required": exact,
        "portfolio_accepted_exceeded_required": exceeded,
        "portfolio_average_max_side_passed_signals": round(avg_port, 4),
        "portfolio_signal_pass_rate_long": {k: long_pass_totals[k] / max(long_rows_p, 1) for k in keys},
        "portfolio_signal_pass_rate_short": {k: short_pass_totals[k] / max(short_rows_p, 1) for k in keys},
    }


def print_diagnostics_summary_block(title: str, diag: Dict[str, Any]) -> None:
    """Human-readable block for console (optional)."""
    print(f"\n{'='*60}")
    print(title)
    print(f"{'='*60}")
    import json

    print(json.dumps(diag, indent=2, default=str))
    print(f"{'='*60}\n")
