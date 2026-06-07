"""Tests for NoiseBoundaryCalculator."""

import pandas as pd
import pytest

from src.strategy.noise_boundary import NoiseBoundaryCalculator


@pytest.fixture
def calculator():
    return NoiseBoundaryCalculator(lookback_days=14)


@pytest.fixture
def flat_daily_bars():
    dates = pd.date_range("2026-01-01", periods=15, freq="B")
    return pd.DataFrame({"timestamp": dates, "close": [500.0] * 15, "open": [500.0] * 15}).set_index("timestamp")


@pytest.fixture
def normal_daily_bars():
    closes = [500.0 * (1.01 ** i) for i in range(15)]
    dates = pd.date_range("2026-01-01", periods=15, freq="B")
    return pd.DataFrame({"timestamp": dates, "close": closes, "open": closes}).set_index("timestamp")


def test_boundary_calculation_known_returns(calculator, normal_daily_bars):
    result = calculator.calculate_boundaries(normal_daily_bars, 515.0)
    assert result["upper"] > 515.0
    assert result["lower"] < 515.0
    assert abs(result["avg_daily_return"] - 0.01) < 0.001


def test_boundary_symmetry_by_default(normal_daily_bars):
    calculator = NoiseBoundaryCalculator(lookback_days=14)
    result = calculator.calculate_boundaries(normal_daily_bars, 500.0)
    assert abs((result["upper"] - 500.0) - (500.0 - result["lower"])) < 0.001


def test_flat_price_no_crash(calculator, flat_daily_bars):
    result = calculator.calculate_boundaries(flat_daily_bars, 500.0)
    assert result["upper"] == 500.0
    assert result["lower"] == 500.0
    assert result["avg_daily_return"] == 0.0


def test_signal_long(calculator):
    assert calculator.check_signal(511.0, {"upper": 510.0, "lower": 490.0}) == "LONG"


def test_signal_short(calculator):
    assert calculator.check_signal(489.0, {"upper": 510.0, "lower": 490.0}) == "SHORT"


def test_signal_none_inside_band(calculator):
    assert calculator.check_signal(500.0, {"upper": 510.0, "lower": 490.0}) == "NONE"


def test_signal_at_exact_boundary_is_none(calculator):
    assert calculator.check_signal(510.0, {"upper": 510.0, "lower": 490.0}) == "NONE"


def test_gap_down_widens_upper_boundary(calculator, normal_daily_bars):
    yesterday_close = normal_daily_bars["close"].iloc[-1]
    today_open = yesterday_close * 0.98
    result = NoiseBoundaryCalculator(lookback_days=14, legacy_gap_adjustment=True).calculate_boundaries(
        normal_daily_bars, today_open
    )
    no_gap = NoiseBoundaryCalculator(lookback_days=14, legacy_gap_adjustment=False)
    result_no_gap = no_gap.calculate_boundaries(normal_daily_bars, today_open)
    assert result["upper"] > result_no_gap["upper"]


def test_gap_up_widens_lower_boundary(calculator, normal_daily_bars):
    yesterday_close = normal_daily_bars["close"].iloc[-1]
    today_open = yesterday_close * 1.02
    result = NoiseBoundaryCalculator(lookback_days=14, legacy_gap_adjustment=True).calculate_boundaries(
        normal_daily_bars, today_open
    )
    no_gap = NoiseBoundaryCalculator(lookback_days=14, legacy_gap_adjustment=False)
    result_no_gap = no_gap.calculate_boundaries(normal_daily_bars, today_open)
    assert result["lower"] < result_no_gap["lower"]


def test_calculate_boundaries_requires_minimum_returns():
    dates = pd.date_range("2026-01-01", periods=14, freq="B")
    bars = pd.DataFrame({"timestamp": dates, "close": [500.0] * 14, "open": [500.0] * 14}).set_index("timestamp")
    calculator = NoiseBoundaryCalculator(lookback_days=14)
    with pytest.raises(ValueError, match="requires at least 14 returns; found 13"):
        calculator.calculate_boundaries(bars, 500.0)


def test_signed_mean_can_be_enabled_with_legacy_flag():
    closes = [100.0, 120.0, 108.0, 118.8]
    dates = pd.date_range("2026-01-01", periods=4, freq="B")
    bars = pd.DataFrame({"timestamp": dates, "close": closes, "open": closes}).set_index("timestamp")
    absolute_calc = NoiseBoundaryCalculator(lookback_days=3, use_absolute_returns=True)
    signed_calc = NoiseBoundaryCalculator(lookback_days=3, use_absolute_returns=False)
    absolute_result = absolute_calc.calculate_boundaries(bars, 100.0)
    signed_result = signed_calc.calculate_boundaries(bars, 100.0)

    assert absolute_result["avg_daily_return"] > signed_result["avg_daily_return"]
    assert signed_result["avg_daily_return"] > 0.0
