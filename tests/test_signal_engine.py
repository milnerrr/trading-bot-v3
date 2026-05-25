"""Tests for SignalEngine. All dependencies are mocked."""

from datetime import datetime
from unittest.mock import MagicMock

import pytest
import pytz

from src.strategy.signal_engine import SignalEngine


NY_TZ = pytz.timezone("America/New_York")


def ny_time(hour, minute):
    return datetime.now(NY_TZ).replace(hour=hour, minute=minute, second=0, microsecond=0)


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


def test_vwap_exit_triggers_long_close_below_vwap(engine):
    pos = MagicMock()
    pos.side = "long"
    pos.avg_entry_price = 600.0
    should_exit, _ = engine.evaluate_exit_signal(
        597.0,
        pos,
        {"upper": 610.0, "lower": 598.0, "avg_daily_return": 0.01},
        vwap=598.5,
    )
    assert should_exit is True


def test_no_exit_when_price_above_vwap_in_long(engine):
    pos = MagicMock()
    pos.side = "long"
    should_exit, _ = engine.evaluate_exit_signal(
        605.0,
        pos,
        {"upper": 610.0, "lower": 590.0, "avg_daily_return": 0.01},
        vwap=600.0,
    )
    assert should_exit is False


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

