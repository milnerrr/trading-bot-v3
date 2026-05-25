"""Discrete backtest engine — causal fills and no same-bar lookahead on entry."""

from datetime import datetime, timezone

import pandas as pd

from core.intraday_strategies.metadata import build_intraday_metadata
from core.regime_strategies import Direction, Signal
from backtest.discrete_engine import DiscreteBacktestEngine


def _signal(entry: float, stop: float, tp: float, *, strategy_id: str = "vwap_mr") -> Signal:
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
        strategy_name=strategy_id,
        metadata=build_intraday_metadata(
            intraday_strategy_id=strategy_id,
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


def test_fee_edge_rejects_signal_before_trade_open():
    eng = DiscreteBacktestEngine(
        initial_capital=10_000,
        fill_delay_bars=0,
        min_expected_edge_vs_fees=1.5,
        symbol="BTC/USD",
    )
    sig = _signal(100.0, 99.0, 100.2)
    sig.metadata["expected_edge_pct"] = 0.001
    sig.metadata["estimated_round_trip_fee_pct"] = 0.005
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
    assert len(eng.trades) == 0
    assert eng.rejected_by_reason()["fee_edge"] == 1


def test_conservative_same_bar_policy_blocks_tp_only_exit():
    eng = DiscreteBacktestEngine(
        initial_capital=10_000,
        fill_delay_bars=0,
        same_bar_exit_policy="conservative",
        symbol="BTC/USD",
    )
    sig = _signal(100.0, 95.0, 101.0)
    eng.apply_signal(sig, bar_index=0, bar_time=pd.Timestamp("2024-01-01", tz="UTC"))
    eng.update_open_positions(
        bar_index=0,
        bar_time=pd.Timestamp("2024-01-01", tz="UTC"),
        open_px=100,
        high_px=101.5,
        low_px=99.5,
        close_px=100.5,
    )
    assert len(eng.positions) == 1
    assert len(eng.trades) == 0


def test_stop_cooldown_is_strategy_specific():
    eng = DiscreteBacktestEngine(
        initial_capital=10_000,
        fill_delay_bars=0,
        strategy_cooldown_bars={"vwap_mr": 12, "ema_momentum": 6},
        symbol="BTC/USD",
    )
    vwap_sig = _signal(100.0, 99.0, 110.0)
    vwap_sig.metadata["intraday_strategy_id"] = "vwap_mr"
    ema_sig = _signal(100.0, 99.0, 110.0)
    ema_sig.metadata["intraday_strategy_id"] = "ema_momentum"

    eng.apply_signal(vwap_sig, bar_index=0, bar_time=pd.Timestamp("2024-01-01", tz="UTC"))
    eng.update_open_positions(
        bar_index=0,
        bar_time=pd.Timestamp("2024-01-01", tz="UTC"),
        open_px=100,
        high_px=100.2,
        low_px=98.9,
        close_px=99.0,
    )
    assert eng.rejected_by_reason()["cooldown"] == 0

    eng.apply_signal(vwap_sig, bar_index=1, bar_time=pd.Timestamp("2024-01-01 00:05", tz="UTC"))
    eng.apply_signal(ema_sig, bar_index=1, bar_time=pd.Timestamp("2024-01-01 00:05", tz="UTC"))
    assert eng.rejected_by_reason()["cooldown"] == 1
    assert eng.pending_entry is not None
    assert eng.pending_entry["strategy_id"] == "ema_momentum"


def test_time_stop_exit_reason_is_recorded():
    eng = DiscreteBacktestEngine(initial_capital=10_000, fill_delay_bars=0, symbol="BTC/USD")
    sig = _signal(100.0, 95.0, 110.0, strategy_id="bb_keltner_squeeze")
    sig.metadata["max_hold_bars"] = 1

    eng.apply_signal(sig, bar_index=0, bar_time=pd.Timestamp("2024-01-01", tz="UTC"))
    eng.update_open_positions(
        bar_index=0,
        bar_time=pd.Timestamp("2024-01-01", tz="UTC"),
        open_px=100,
        high_px=101,
        low_px=99,
        close_px=100,
    )
    eng.update_open_positions(
        bar_index=1,
        bar_time=pd.Timestamp("2024-01-01 00:05", tz="UTC"),
        open_px=100,
        high_px=101,
        low_px=99,
        close_px=100.5,
    )

    assert len(eng.positions) == 0
    assert eng.trades[0].strategy_id == "bb_keltner_squeeze"
    assert eng.trades[0].exit_reason == "time_stop"


def test_trailing_atr_exit_reason_is_recorded():
    eng = DiscreteBacktestEngine(initial_capital=10_000, fill_delay_bars=0, symbol="BTC/USD")
    sig = _signal(100.0, 95.0, 120.0, strategy_id="bb_keltner_squeeze")
    sig.metadata.update(
        {
            "enable_trailing_atr": True,
            "atr": 2.0,
            "trail_after_atr_multiple": 1.0,
            "trailing_atr_multiple": 1.0,
        }
    )

    eng.apply_signal(sig, bar_index=0, bar_time=pd.Timestamp("2024-01-01", tz="UTC"))
    eng.update_open_positions(
        bar_index=0,
        bar_time=pd.Timestamp("2024-01-01", tz="UTC"),
        open_px=100,
        high_px=104,
        low_px=101.5,
        close_px=103,
    )

    assert len(eng.positions) == 0
    assert eng.trades[0].exit_reason == "trailing_stop"
