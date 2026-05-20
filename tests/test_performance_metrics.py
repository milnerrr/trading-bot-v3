"""Tests for backtest performance metrics."""

from __future__ import annotations

import math

import pandas as pd
import pytest

from backtest.performance import compute_profit_factor, profit_factor_for_json


def test_profit_factor_winners_and_losers():
    trades = pd.DataFrame({"net_pnl": [2.0, -1.0, 3.0, -0.5]})
    assert compute_profit_factor(trades) == pytest.approx(5.0 / 1.5)


def test_profit_factor_no_losers_returns_inf():
    trades = pd.DataFrame({"net_pnl": [1.0, 2.0]})
    assert compute_profit_factor(trades) == float("inf")


def test_profit_factor_no_winners_returns_zero():
    trades = pd.DataFrame({"net_pnl": [-1.0, -2.0]})
    assert compute_profit_factor(trades) == 0.0


def test_profit_factor_empty_returns_zero():
    assert compute_profit_factor(pd.DataFrame()) == 0.0


def test_profit_factor_for_json_maps_inf():
    assert profit_factor_for_json(float("inf")) == 1e9
    assert profit_factor_for_json(1.25) == pytest.approx(1.25)
