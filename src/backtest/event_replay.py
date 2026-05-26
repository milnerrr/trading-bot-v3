"""Event-driven minute-bar replay engine for backtests."""

from __future__ import annotations

from datetime import time
from typing import Any

import pandas as pd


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
        self._eod_flat_time = time(15, 55)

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
        if len(daily_bars) < 2:
            equity = float(self.executor.broker.get_equity())
            self._daily_equity_rows.append(
                {
                    "date": pd.Timestamp(session_date).date().isoformat(),
                    "start_equity": equity,
                    "end_equity": equity,
                    "realised_pnl": 0.0,
                    "unrealised_pnl": self.executor.broker.unrealised_pnl,
                    "gross_exposure": 0.0,
                    "net_exposure": 0.0,
                }
            )
            return {"session_date": str(session_date), "trade_count": len(self.executor.get_trade_log()), "daily_equity": None}
        today_open = self.data_provider.get_today_open(session_date)
        boundaries = self.signal_engine.noise_calculator.calculate_boundaries(daily_bars, today_open)
        try:
            vix = self.data_provider.get_vix_for_date(session_date)
        except ValueError:
            vix = 0.0
        eod_flat_triggered = False

        start_equity = float(self.executor.broker.get_equity())
        for idx, bar in bars.iterrows():
            ts = pd.Timestamp(bar["timestamp_et"]).to_pydatetime()
            self.clock.set_time(ts)
            bar_obj = type(
                "Bar",
                (),
                {
                    "high": float(bar["high"]),
                    "low": float(bar["low"]),
                    "close": float(bar["close"]),
                    "volume": float(bar.get("volume", 0.0)),
                },
            )()
            vwap = self.signal_engine.vwap_calculator.update(bar_obj)
            current_price = float(bar["close"])
            self.executor.broker.mark_to_market(symbol, current_price, ts)
            existing_position = self.executor.broker.get_position(symbol)
            should_exit, exit_reason = self.signal_engine.evaluate_exit_signal(
                current_price,
                existing_position,
                boundaries,
                vwap=vwap,
            )
            if should_exit:
                self.executor.handle_exit(exit_reason, bar)
                self._event_log.append(
                    {"event": "exit_signal", "timestamp": ts.isoformat(), "reason": exit_reason, "price": current_price}
                )

            signal = self.signal_engine.evaluate_entry_signal(
                current_price,
                ts,
                boundaries,
                existing_position,
                vix_spot=vix,
            )
            if signal != "NONE":
                self.executor.handle_signal(signal, bar, boundaries, vwap, vix)
                self._event_log.append({"event": "entry_signal", "timestamp": ts.isoformat(), "signal": signal})

            if ts.time() >= self._eod_flat_time and not eod_flat_triggered:
                self.executor.force_flat("eod_flat", bar)
                eod_flat_triggered = True
                self._event_log.append({"event": "force_flat", "timestamp": ts.isoformat(), "reason": "eod_flat"})

            next_bar = bars.iloc[idx + 1] if idx + 1 < len(bars) else None
            self.executor.process_fills(bar, next_bar)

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
        for session_date in sessions:
            self.run_session(session_date, params)
        daily_equity_df = pd.DataFrame(self._daily_equity_rows)
        return {
            "sessions": sessions,
            "trade_log": self.executor.get_trade_log(),
            "order_log": self.executor.get_order_log(),
            "daily_equity": daily_equity_df,
            "event_log": list(self._event_log),
        }
