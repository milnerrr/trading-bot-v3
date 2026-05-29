"""Event-driven minute-bar replay engine for backtests."""

from __future__ import annotations

from collections import namedtuple
from datetime import time
from typing import Any

import numpy as np
import pandas as pd


# Lightweight bar surrogate. Defined once at module scope to avoid the per-bar
# `type("Bar", (), {...})()` allocation that previously dominated CPU time.
Bar = namedtuple("Bar", ["high", "low", "close", "volume"])

# Entry signals can only fire at :00 and :30 (see strategy spec). Gating the
# evaluate_entry_signal call on the minute saves ~28 of every 30 calls.
_ENTRY_MINUTES = frozenset({0, 30})

_EOD_FLAT_TIME = time(15, 55)


def worst_case_price_for_side(bar: Bar, side: str | None) -> float:
    if str(side or "").lower() == "short":
        return float(bar.high)
    return float(bar.low)


class EventReplayEngine:
    """Replays one-minute bars and delegates decisions to live strategy modules."""

    def __init__(self, data_provider, signal_engine, executor, risk_manager, clock, config) -> None:
        self.data_provider = data_provider
        self.signal_engine = signal_engine
        self.executor = executor
        self.risk_manager = risk_manager
        self.clock = clock
        self.config = config
        self._daily_equity_rows: list[dict[str, Any]] = []
        self._event_log: list[dict[str, Any]] = []
        self._vwap_diag_rows: list[dict[str, Any]] = []
        self._position_diag_state: dict[str, dict[str, Any]] = {}
        self._eod_flat_time = _EOD_FLAT_TIME

    def run_session(self, session_date, params: dict) -> dict:
        _ = params
        bars = self.data_provider.get_session_bars(session_date)
        if bars.empty:
            return {"session_date": str(session_date), "trade_count": 0, "daily_equity": None}
        symbol = self.config["symbol"]
        self.signal_engine.vwap_calculator.reset_session()
        self.risk_manager.initialise_session()
        lookback = int(self.config.get("noise_boundary", {}).get("lookback_days", 14))
        daily_bars = self.data_provider.get_daily_bars_before(session_date, lookback + 1)
        required_rows = lookback + 1
        if len(daily_bars) < required_rows:
            raise ValueError(
                f"Session {session_date} requires at least {required_rows} daily bars for noise boundary calculation; "
                f"found {len(daily_bars)}."
            )
        today_open = self.data_provider.get_today_open(session_date)
        boundaries = self.signal_engine.noise_calculator.calculate_boundaries(daily_bars, today_open)
        try:
            vix = self.data_provider.get_vix_for_date(session_date)
        except ValueError:
            vix = 0.0
        eod_flat_triggered = False

        start_equity = float(self.executor.broker.get_equity())

        # Pull columns into numpy / object arrays once. The per-bar .iterrows()
        # path was ~5-10x slower than direct numpy indexing.
        n = len(bars)
        ts_arr = bars["timestamp_et"].to_numpy()  # ndarray of pandas Timestamps (tz-aware)
        high_arr = bars["high"].to_numpy(dtype=float)
        low_arr = bars["low"].to_numpy(dtype=float)
        close_arr = bars["close"].to_numpy(dtype=float)
        if "volume" in bars.columns:
            volume_arr = bars["volume"].to_numpy(dtype=float)
        else:
            volume_arr = np.zeros(n, dtype=float)

        # process_fills and handle_exit/handle_signal still take a Series-like
        # "bar" object. Keep the original DataFrame rows accessible by integer
        # index without paying the iterrows hash cost.
        bars_iloc = bars.iloc

        for i in range(n):
            ts_obj = ts_arr[i]
            ts = ts_obj.to_pydatetime() if isinstance(ts_obj, pd.Timestamp) else pd.Timestamp(ts_obj).to_pydatetime()
            self.clock.set_time(ts)

            bar_obj = Bar(
                high=high_arr[i],
                low=low_arr[i],
                close=close_arr[i],
                volume=volume_arr[i],
            )
            vwap = self.signal_engine.vwap_calculator.update(bar_obj)
            current_price = close_arr[i]
            self.executor.broker.mark_to_market(symbol, current_price, ts)
            existing_position = self.executor.broker.get_position(symbol)
            bar_row = bars_iloc[i]
            self._record_vwap_diagnostic(ts, symbol, existing_position, current_price, vwap)

            active_side = self.risk_manager.current_position_side
            if active_side is not None:
                worst_case_price = worst_case_price_for_side(bar_obj, active_side)
                should_skip_bar = self.executor.pre_bar_risk_checks(bar_row, worst_case_price)
                if should_skip_bar:
                    next_bar = bars_iloc[i + 1] if i + 1 < n else None
                    self.executor.process_fills(bar_row, next_bar)
                    continue
                trailing_stop_triggered = self.executor.process_trailing_stops(bar_row)
                if trailing_stop_triggered:
                    next_bar = bars_iloc[i + 1] if i + 1 < n else None
                    self.executor.process_fills(bar_row, next_bar)
                    continue

            should_exit, exit_reason, crossed_session_vwap = self.signal_engine.evaluate_exit_signal(
                current_price,
                existing_position,
                boundaries,
                vwap=vwap,
                current_time=ts,
            )
            if should_exit:
                self.executor.handle_exit(exit_reason, bar_row, crossed_session_vwap=crossed_session_vwap)
                self._event_log.append(
                    {
                        "event": "exit_signal",
                        "timestamp": ts.isoformat(),
                        "reason": exit_reason,
                        "price": current_price,
                        "crossed_session_vwap": crossed_session_vwap,
                    }
                )

            # Entry signals are only valid at :00 and :30. Gate the call to
            # avoid 28 wasted evaluate_entry_signal invocations per 30 bars.
            if ts.minute in _ENTRY_MINUTES:
                signal = self.signal_engine.evaluate_entry_signal(
                    current_price,
                    ts,
                    boundaries,
                    existing_position,
                    vix_spot=vix,
                )
                if signal != "NONE":
                    self.executor.handle_signal(signal, bar_row, boundaries, vwap, vix)
                    self._event_log.append({"event": "entry_signal", "timestamp": ts.isoformat(), "signal": signal})

            if ts.time() >= self._eod_flat_time and not eod_flat_triggered:
                self.executor.force_flat("eod_flat", bar_row)
                eod_flat_triggered = True
                self._event_log.append({"event": "force_flat", "timestamp": ts.isoformat(), "reason": "eod_flat"})

            next_bar = bars_iloc[i + 1] if i + 1 < n else None
            self.executor.process_fills(bar_row, next_bar)

        end_equity = float(self.executor.broker.get_equity())
        summary = self.risk_manager.get_session_summary()
        self._daily_equity_rows.append(
            {
                "date": pd.Timestamp(session_date).date().isoformat(),
                "start_equity": start_equity,
                "end_equity": end_equity,
                "realised_pnl": summary["session_pnl"],
                "unrealised_pnl": self.executor.broker.unrealised_pnl,
                "gross_exposure": sum(abs(p.qty) * p.last_price for p in self.executor.broker.get_positions()),
                "net_exposure": sum(p.qty * p.last_price for p in self.executor.broker.get_positions()),
            }
        )
        return {
            "session_date": pd.Timestamp(session_date).date().isoformat(),
            "trade_count": len(self.executor.get_trade_log()),
            "daily_equity": self._daily_equity_rows[-1],
        }

    def run_period(self, start_date, end_date, params: dict) -> dict:
        sessions = self.data_provider.get_trading_sessions(start_date, end_date)
        self._daily_equity_rows = []
        self._event_log = []
        self._vwap_diag_rows = []
        self._position_diag_state = {}
        for session_date in sessions:
            self.run_session(session_date, params)
        daily_equity_df = pd.DataFrame(self._daily_equity_rows)
        return {
            "sessions": sessions,
            "trade_log": self.executor.get_trade_log(),
            "order_log": self.executor.get_order_log(),
            "daily_equity": daily_equity_df,
            "event_log": list(self._event_log),
            "vwap_diagnostic": pd.DataFrame(self._vwap_diag_rows),
        }

    def _record_vwap_diagnostic(
        self,
        ts,
        symbol: str,
        existing_position: Any | None,
        current_price: float,
        session_vwap: float | None,
    ) -> None:
        if existing_position is None:
            self._position_diag_state.clear()
            return

        side = "long" if float(getattr(existing_position, "qty", 0)) >= 0 else "short"
        entry_price = float(getattr(existing_position, "avg_entry_price", current_price))
        entry_time = getattr(existing_position, "entry_time", None)
        entry_time_iso = entry_time.isoformat() if entry_time is not None else ""
        trade_id = f"{symbol}:{side}:{entry_time_iso}:{entry_price:.6f}"
        state = self._position_diag_state.get(trade_id)
        if state is None:
            state = {"prev_delta": None, "vwap_cross_observed": False}

        if side == "long":
            in_profit = current_price > entry_price
        else:
            in_profit = current_price < entry_price

        delta = None if session_vwap is None else float(current_price) - float(session_vwap)
        prev_delta = state.get("prev_delta")
        cross_this_bar = False
        if delta is not None:
            if prev_delta is not None:
                cross_this_bar = (delta == 0.0) or (prev_delta == 0.0) or ((delta > 0.0) != (prev_delta > 0.0))
            state["prev_delta"] = delta
        if cross_this_bar:
            state["vwap_cross_observed"] = True

        self._position_diag_state = {trade_id: state}
        self._vwap_diag_rows.append(
            {
                "timestamp": ts.isoformat(),
                "symbol": symbol,
                "side": side,
                "entry_time": entry_time_iso,
                "entry_price": entry_price,
                "current_price": float(current_price),
                "session_vwap": float(session_vwap) if session_vwap is not None else None,
                "in_profit": bool(in_profit),
                "vwap_cross_observed": bool(state["vwap_cross_observed"]),
                "vwap_intersect_this_bar": bool(cross_this_bar),
            }
        )
