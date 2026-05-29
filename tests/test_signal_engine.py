"""Tests for SignalEngine. All dependencies are mocked."""

from datetime import datetime, timedelta
from unittest.mock import MagicMock

import pytest
import pytz

from src.strategy.signal_engine import SignalEngine


NY_TZ = pytz.timezone("America/New_York")


def ny_time(hour, minute):
    return NY_TZ.localize(datetime(2026, 1, 5, hour, minute, 0))


@pytest.fixture
def mock_noise_calc():
    calc = MagicMock()
    calc.check_signal.return_value = "LONG"
    calc.calculate_boundaries.return_value = {"upper": 610.0, "lower": 590.0, "avg_daily_return": 0.01}
    return calc


@pytest.fixture
def mock_vwap_calc():
    calc = MagicMock()
    calc.get_vwap.return_value = 600.0
    return calc


@pytest.fixture
def mock_risk_manager():
    rm = MagicMock()
    rm.is_halted = False
    rm.check_order.return_value = (True, "")
    rm.calculate_position_size.return_value = 50
    return rm


@pytest.fixture
def engine(mock_noise_calc, mock_vwap_calc, mock_risk_manager):
    return SignalEngine(
        noise_calculator=mock_noise_calc,
        vwap_calculator=mock_vwap_calc,
        risk_manager=mock_risk_manager,
        executor=MagicMock(),
    )


def _position(side: str = "long", entry_time: datetime | None = None):
    pos = MagicMock()
    pos.side = side
    pos.entry_time = entry_time
    pos.avg_entry_price = 600.0
    pos.consecutive_boundary_breach_bars = 0
    pos.symbol = "SPY"
    return pos


def test_no_signal_before_market_open_buffer(engine):
    signal = engine.evaluate_entry_signal(
        615.0,
        ny_time(9, 45),
        {"upper": 610.0, "lower": 590.0, "avg_daily_return": 0.01},
        None,
    )
    assert signal == "NONE"


def test_long_signal_emitted_at_half_hour_mark(engine):
    signal = engine.evaluate_entry_signal(
        615.0,
        ny_time(10, 30),
        {"upper": 610.0, "lower": 590.0, "avg_daily_return": 0.01},
        None,
    )
    assert signal == "LONG"


def test_no_signal_if_already_long(engine):
    pos = MagicMock()
    pos.side = "long"
    signal = engine.evaluate_entry_signal(
        615.0,
        ny_time(11, 0),
        {"upper": 610.0, "lower": 590.0, "avg_daily_return": 0.01},
        pos,
    )
    assert signal == "NONE"


def test_boundary_exit_requires_confirmation_bars(mock_noise_calc, mock_vwap_calc, mock_risk_manager):
    config = {"signal_engine": {"boundary_exit_confirmation_bars": 2, "min_holding_minutes": 0}}
    local_engine = SignalEngine(
        noise_calculator=mock_noise_calc,
        vwap_calculator=mock_vwap_calc,
        risk_manager=mock_risk_manager,
        executor=MagicMock(),
        config=config,
    )
    pos = _position("long", ny_time(10, 30))
    first_should_exit, _, _ = local_engine.evaluate_exit_signal(
        597.0,
        pos,
        {"upper": 610.0, "lower": 598.0, "avg_daily_return": 0.01},
        vwap=598.5,
        current_time=ny_time(10, 31),
    )
    second_should_exit, reason, crossed_vwap = local_engine.evaluate_exit_signal(
        597.1,
        pos,
        {"upper": 610.0, "lower": 598.0, "avg_daily_return": 0.01},
        vwap=598.4,
        current_time=ny_time(10, 32),
    )
    assert first_should_exit is False
    assert second_should_exit is True
    assert reason == "boundary_exit"
    assert crossed_vwap is True


def test_min_holding_blocks_early_boundary_exit(mock_noise_calc, mock_vwap_calc, mock_risk_manager):
    config = {"signal_engine": {"boundary_exit_confirmation_bars": 1, "min_holding_minutes": 5}}
    local_engine = SignalEngine(
        noise_calculator=mock_noise_calc,
        vwap_calculator=mock_vwap_calc,
        risk_manager=mock_risk_manager,
        executor=MagicMock(),
        config=config,
    )
    entry_time = ny_time(10, 30)
    pos = _position("long", entry_time)

    early_should_exit, _, _ = local_engine.evaluate_exit_signal(
        597.0,
        pos,
        {"upper": 610.0, "lower": 598.0, "avg_daily_return": 0.01},
        vwap=598.5,
        current_time=entry_time + timedelta(minutes=4),
    )
    late_should_exit, reason, _ = local_engine.evaluate_exit_signal(
        597.0,
        pos,
        {"upper": 610.0, "lower": 598.0, "avg_daily_return": 0.01},
        vwap=598.5,
        current_time=entry_time + timedelta(minutes=6),
    )

    assert early_should_exit is False
    assert late_should_exit is True
    assert reason == "boundary_exit"


def test_hard_stop_bypasses_confirmation_and_min_hold(mock_noise_calc, mock_vwap_calc, mock_risk_manager):
    config = {"signal_engine": {"boundary_exit_confirmation_bars": 3, "min_holding_minutes": 10}}
    local_engine = SignalEngine(
        noise_calculator=mock_noise_calc,
        vwap_calculator=mock_vwap_calc,
        risk_manager=mock_risk_manager,
        executor=MagicMock(),
        config=config,
    )
    pos = _position("short", ny_time(10, 30))
    should_exit, reason, crossed_vwap = local_engine.evaluate_exit_signal(
        605.0,
        pos,
        {"upper": 610.0, "lower": 590.0, "avg_daily_return": 0.01},
        vwap=600.0,
        current_time=ny_time(10, 31),
        hard_stop_triggered=True,
    )
    assert should_exit is True
    assert reason == "hard_stop"
    assert crossed_vwap is False


def test_confirmation_counter_resets_on_non_breach_bar(mock_noise_calc, mock_vwap_calc, mock_risk_manager):
    config = {"signal_engine": {"boundary_exit_confirmation_bars": 2, "min_holding_minutes": 0}}
    local_engine = SignalEngine(
        noise_calculator=mock_noise_calc,
        vwap_calculator=mock_vwap_calc,
        risk_manager=mock_risk_manager,
        executor=MagicMock(),
        config=config,
    )
    pos = _position("short", ny_time(11, 0))
    local_engine.evaluate_exit_signal(
        611.0,
        pos,
        {"upper": 610.0, "lower": 590.0, "avg_daily_return": 0.01},
        vwap=609.5,
        current_time=ny_time(11, 1),
    )
    local_engine.evaluate_exit_signal(
        609.0,
        pos,
        {"upper": 610.0, "lower": 590.0, "avg_daily_return": 0.01},
        vwap=609.5,
        current_time=ny_time(11, 2),
    )
    should_exit, _, _ = local_engine.evaluate_exit_signal(
        611.2,
        pos,
        {"upper": 610.0, "lower": 590.0, "avg_daily_return": 0.01},
        vwap=609.5,
        current_time=ny_time(11, 3),
    )
    assert should_exit is False


def test_legacy_behaviour_with_confirmation_1_and_min_hold_0(mock_noise_calc, mock_vwap_calc, mock_risk_manager):
    config = {"signal_engine": {"boundary_exit_confirmation_bars": 1, "min_holding_minutes": 0}}
    local_engine = SignalEngine(
        noise_calculator=mock_noise_calc,
        vwap_calculator=mock_vwap_calc,
        risk_manager=mock_risk_manager,
        executor=MagicMock(),
        config=config,
    )
    pos = _position("long", ny_time(12, 0))
    boundaries = {"upper": 610.0, "lower": 598.0, "avg_daily_return": 0.01}
    prices = [600.0, 598.2, 597.9, 599.0, 597.5]
    vwaps = [599.5, 598.1, 598.4, 598.8, 598.3]
    times = [ny_time(12, 1), ny_time(12, 2), ny_time(12, 3), ny_time(12, 4), ny_time(12, 5)]

    observed = []
    expected = []
    for price, vwap, ts in zip(prices, vwaps, times):
        should_exit, reason, crossed_vwap = local_engine.evaluate_exit_signal(
            price,
            pos,
            boundaries,
            vwap=vwap,
            current_time=ts,
        )
        observed.append((should_exit, reason, crossed_vwap))
        expected_breach = price < max(boundaries["lower"], vwap)
        expected_crossed = price < vwap
        expected.append((expected_breach, "boundary_exit" if expected_breach else "", expected_crossed if expected_breach else False))

    assert observed == expected


def test_vwap_take_profit_long_below_threshold_does_not_fire(mock_noise_calc, mock_vwap_calc, mock_risk_manager):
    local_engine = SignalEngine(
        noise_calculator=mock_noise_calc,
        vwap_calculator=mock_vwap_calc,
        risk_manager=mock_risk_manager,
        executor=MagicMock(),
        config={"signal_engine": {"vwap_tp_min_profit_pct": 0.15}, "vwap_take_profit": {"enabled": True}},
    )
    pos = _position("long", ny_time(10, 0))
    pos.avg_entry_price = 599.0
    should_exit, reason, _ = local_engine.evaluate_exit_signal(
        599.7,
        pos,
        {"upper": 620.0, "lower": 590.0, "avg_daily_return": 0.01},
        vwap=599.7,
        current_time=ny_time(10, 31),
    )
    assert should_exit is False
    assert reason == ""


def test_vwap_take_profit_long_at_threshold_fires(mock_noise_calc, mock_vwap_calc, mock_risk_manager):
    local_engine = SignalEngine(
        noise_calculator=mock_noise_calc,
        vwap_calculator=mock_vwap_calc,
        risk_manager=mock_risk_manager,
        executor=MagicMock(),
        config={"signal_engine": {"vwap_tp_min_profit_pct": 0.15}, "vwap_take_profit": {"enabled": True}},
    )
    pos = _position("long", ny_time(10, 0))
    pos.avg_entry_price = 599.0
    should_exit, reason, crossed_vwap = local_engine.evaluate_exit_signal(
        599.9,
        pos,
        {"upper": 620.0, "lower": 590.0, "avg_daily_return": 0.01},
        vwap=599.8,
        current_time=ny_time(10, 31),
    )
    assert should_exit is True
    assert reason == "vwap_take_profit"
    assert crossed_vwap is True


def test_vwap_take_profit_short_below_threshold_does_not_fire(mock_noise_calc, mock_vwap_calc, mock_risk_manager):
    local_engine = SignalEngine(
        noise_calculator=mock_noise_calc,
        vwap_calculator=mock_vwap_calc,
        risk_manager=mock_risk_manager,
        executor=MagicMock(),
        config={"signal_engine": {"vwap_tp_min_profit_pct": 0.15}, "vwap_take_profit": {"enabled": True}},
    )
    pos = _position("short", ny_time(10, 0))
    pos.avg_entry_price = 602.0
    should_exit, reason, _ = local_engine.evaluate_exit_signal(
        601.4,
        pos,
        {"upper": 610.0, "lower": 580.0, "avg_daily_return": 0.01},
        vwap=601.5,
        current_time=ny_time(10, 31),
    )
    assert should_exit is False
    assert reason == ""


def test_vwap_take_profit_short_at_threshold_fires(mock_noise_calc, mock_vwap_calc, mock_risk_manager):
    local_engine = SignalEngine(
        noise_calculator=mock_noise_calc,
        vwap_calculator=mock_vwap_calc,
        risk_manager=mock_risk_manager,
        executor=MagicMock(),
        config={"signal_engine": {"vwap_tp_min_profit_pct": 0.15}, "vwap_take_profit": {"enabled": True}},
    )
    pos = _position("short", ny_time(10, 0))
    pos.avg_entry_price = 602.0
    should_exit, reason, crossed_vwap = local_engine.evaluate_exit_signal(
        601.0,
        pos,
        {"upper": 610.0, "lower": 580.0, "avg_daily_return": 0.01},
        vwap=601.1,
        current_time=ny_time(10, 31),
    )
    assert should_exit is True
    assert reason == "vwap_take_profit"
    assert crossed_vwap is True


def test_vwap_take_profit_defaults_to_point_fifteen_pct_threshold(mock_noise_calc, mock_vwap_calc, mock_risk_manager):
    local_engine = SignalEngine(
        noise_calculator=mock_noise_calc,
        vwap_calculator=mock_vwap_calc,
        risk_manager=mock_risk_manager,
        executor=MagicMock(),
        config={"vwap_take_profit": {"enabled": True}},
    )
    pos = _position("long", ny_time(10, 0))
    pos.avg_entry_price = 599.0
    below_should_exit, below_reason, _ = local_engine.evaluate_exit_signal(
        599.7,
        pos,
        {"upper": 620.0, "lower": 580.0, "avg_daily_return": 0.01},
        vwap=599.7,
        current_time=ny_time(10, 31),
    )
    at_should_exit, at_reason, _ = local_engine.evaluate_exit_signal(
        599.9,
        pos,
        {"upper": 620.0, "lower": 580.0, "avg_daily_return": 0.01},
        vwap=599.8,
        current_time=ny_time(10, 32),
    )
    assert below_should_exit is False
    assert below_reason == ""
    assert at_should_exit is True
    assert at_reason == "vwap_take_profit"


def test_vwap_take_profit_can_be_disabled(mock_noise_calc, mock_vwap_calc, mock_risk_manager):
    local_engine = SignalEngine(
        noise_calculator=mock_noise_calc,
        vwap_calculator=mock_vwap_calc,
        risk_manager=mock_risk_manager,
        executor=MagicMock(),
        config={"signal_engine": {"vwap_tp_min_profit_pct": 0.0}, "vwap_take_profit": {"enabled": False}},
    )
    pos = _position("long", ny_time(10, 0))
    pos.avg_entry_price = 599.0
    should_exit, reason, _ = local_engine.evaluate_exit_signal(
        600.0,
        pos,
        {"upper": 620.0, "lower": 580.0, "avg_daily_return": 0.01},
        vwap=601.0,
        current_time=ny_time(10, 31),
    )
    assert should_exit is True
    assert reason == "boundary_exit"


def test_vwap_take_profit_wins_when_both_exit_paths_trigger(mock_noise_calc, mock_vwap_calc, mock_risk_manager):
    local_engine = SignalEngine(
        noise_calculator=mock_noise_calc,
        vwap_calculator=mock_vwap_calc,
        risk_manager=mock_risk_manager,
        executor=MagicMock(),
        config={
            "signal_engine": {"boundary_exit_confirmation_bars": 1, "vwap_tp_min_profit_pct": 0.0},
            "vwap_take_profit": {"enabled": True},
        },
    )
    pos = _position("long", ny_time(10, 0))
    pos.avg_entry_price = 599.0
    should_exit, reason, crossed_vwap = local_engine.evaluate_exit_signal(
        600.0,
        pos,
        {"upper": 620.0, "lower": 605.0, "avg_daily_return": 0.01},
        vwap=599.0,
        current_time=ny_time(10, 31),
    )
    assert should_exit is True
    assert reason == "vwap_take_profit"
    assert crossed_vwap is True


def test_halted_bot_suppresses_entry_signals(engine, mock_risk_manager):
    mock_risk_manager.is_halted = True
    signal = engine.evaluate_entry_signal(
        615.0,
        ny_time(11, 0),
        {"upper": 610.0, "lower": 590.0, "avg_daily_return": 0.01},
        None,
    )
    assert signal == "NONE"


def test_no_new_entries_after_1530(engine):
    signal = engine.evaluate_entry_signal(
        615.0,
        ny_time(15, 35),
        {"upper": 610.0, "lower": 590.0, "avg_daily_return": 0.01},
        None,
    )
    assert signal == "NONE"


def test_conflicting_signal_short_when_long(engine, mock_noise_calc):
    mock_noise_calc.check_signal.return_value = "SHORT"
    pos = MagicMock()
    pos.side = "long"
    signal = engine.evaluate_entry_signal(
        585.0,
        ny_time(13, 0),
        {"upper": 610.0, "lower": 590.0, "avg_daily_return": 0.01},
        pos,
    )
    assert signal == "REVERSE_SHORT"
