"""Discrete backtest engine — causal fills and no same-bar lookahead on entry."""

from datetime import datetime, timezone

import pandas as pd

from core.intraday_strategies.metadata import build_intraday_metadata
from core.regime_strategies import Direction, Signal
from backtest.discrete_engine import DiscreteBacktestEngine


def _signal(entry: float, stop: float, tp: float) -> Signal:
    return Signal(
        symbol="BTC/USD",
        direction=Direction.LONG,
        confidence=0.7,
        entry_price=entry,
        stop_loss=stop,
        take_profit=tp,
        position_size_pct=0.05,
        leverage=1.0,
        regime_id=0,
        regime_name="NEUTRAL",
        regime_probability=0.6,
        timestamp=datetime.now(timezone.utc),
        reasoning="test",
        strategy_name="vwap_mr",
        metadata=build_intraday_metadata(
            intraday_strategy_id="vwap_mr",
            fast_regime="RangeCrab",
            expected_edge_pct=0.02,
            estimated_round_trip_fee_pct=0.005,
        ),
    )


def test_entry_fills_on_next_bar_open():
    eng = DiscreteBacktestEngine(initial_capital=10_000, fill_delay_bars=1, symbol="BTC/USD")
    sig = _signal(100.0, 95.0, 105.0)
    eng.apply_signal(sig, bar_index=0, bar_time=pd.Timestamp("2024-01-01", tz="UTC"))
    eng.update_open_positions(
        bar_index=0,
        bar_time=pd.Timestamp("2024-01-01", tz="UTC"),
        open_px=100,
        high_px=101,
        low_px=99,
        close_px=100,
    )
    assert len(eng.positions) == 0
    eng.update_open_positions(
        bar_index=1,
        bar_time=pd.Timestamp("2024-01-01 00:05", tz="UTC"),
        open_px=100,
        high_px=102,
        low_px=99,
        close_px=101,
    )
    assert len(eng.positions) == 1


def test_stop_before_tp_on_same_bar():
    eng = DiscreteBacktestEngine(initial_capital=10_000, fill_delay_bars=0, symbol="BTC/USD")
    sig = _signal(100.0, 98.0, 110.0)
    eng.apply_signal(sig, bar_index=0, bar_time=pd.Timestamp("2024-01-01", tz="UTC"))
    eng.update_open_positions(
        bar_index=0,
        bar_time=pd.Timestamp("2024-01-01", tz="UTC"),
        open_px=100,
        high_px=111,
        low_px=97,
        close_px=100,
    )
    assert len(eng.positions) == 0
    assert len(eng.trades) == 1
    assert eng.trades[0].exit_reason == "stop"
