"""Tests for VWAPCalculator."""

from unittest.mock import MagicMock

import pytest

from src.strategy.vwap import VWAPCalculator


def make_bar(high, low, close, volume):
    bar = MagicMock()
    bar.high, bar.low, bar.close, bar.volume = high, low, close, volume
    return bar


@pytest.fixture
def calc():
    return VWAPCalculator()


def test_vwap_none_before_any_bars(calc):
    assert calc.get_vwap() is None


def test_vwap_single_bar(calc):
    vwap = calc.update(make_bar(102.0, 98.0, 100.0, 1000))
    assert abs(vwap - (102 + 98 + 100) / 3) < 0.0001


def test_vwap_two_bars_known_value(calc):
    calc.update(make_bar(102.0, 98.0, 100.0, 1000))
    vwap = calc.update(make_bar(106.0, 102.0, 104.0, 2000))
    expected = (100.0 * 1000 + 104.0 * 2000) / 3000
    assert abs(vwap - expected) < 0.0001


def test_vwap_reset_clears_state(calc):
    calc.update(make_bar(102.0, 98.0, 100.0, 1000))
    calc.reset_session()
    assert calc.get_vwap() is None


def test_vwap_post_reset_accumulates_fresh(calc):
    calc.update(make_bar(102.0, 98.0, 100.0, 1000))
    calc.reset_session()
    vwap = calc.update(make_bar(106.0, 102.0, 104.0, 500))
    assert abs(vwap - (106 + 102 + 104) / 3) < 0.0001


def test_vwap_zero_volume_bar_does_not_crash(calc):
    try:
        calc.update(make_bar(102.0, 98.0, 100.0, 0))
    except ZeroDivisionError:
        pytest.fail("VWAPCalculator raised ZeroDivisionError on zero-volume bar")

