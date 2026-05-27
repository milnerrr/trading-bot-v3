"""Tests for RiskManager. AlpacaClient and OrderManager are fully mocked."""

from unittest.mock import MagicMock

import pytest

from src.risk.risk_manager import RiskManager


@pytest.fixture
def config():
    return {
        "risk_manager": {
            "max_daily_loss_pct": 2.0,
            "max_daily_loss_absolute_usd": None,
            "max_open_positions": 1,
            "max_position_size_usd": None,
            "max_vix_regime_entry": 80.0,
            "vix_elevated_threshold": 40.0,
            "vix_elevated_size_multiplier": 1.5,
            "emergency_stop_vix": 60.0,
            "hard_stop_pct": 1.5,
        },
        "position_sizing": {
            "mode": "volatility_targeted",
            "target_daily_vol_pct": 2.0,
            "realized_vol_lookback_days": 14,
            "max_leverage": 4.0,
            "max_position_pct_of_equity": 1.0,
        },
    }


@pytest.fixture
def mock_alpaca():
    client = MagicMock()
    client.get_equity.return_value = 20000.0
    client.get_buying_power.return_value = 80000.0
    client.get_positions.return_value = []
    return client


@pytest.fixture
def mock_order_manager():
    return MagicMock()


@pytest.fixture
def rm(config, mock_alpaca, mock_order_manager):
    manager = RiskManager(config, mock_alpaca, mock_order_manager)
    manager.initialise_session()
    return manager


def test_session_initialise_records_equity(rm):
    assert rm.session_start_equity == 20000.0
    assert rm.is_halted is False
    assert rm.session_pnl_usd == 0.0


def test_check_order_approves_valid_order(rm):
    approved, _ = rm.check_order("SPY", qty=10, side="buy", notional_usd=5000.0)
    assert approved is True


def test_daily_loss_limit_pct_halts_bot(rm):
    rm.update_pnl(-410.0)
    approved, _ = rm.check_order("SPY", qty=10, side="buy", notional_usd=5000.0)
    assert approved is False
    assert rm.is_halted is True


def test_daily_loss_absolute_halts_bot(rm):
    rm.config["risk_manager"]["max_daily_loss_absolute_usd"] = 300.0
    rm.update_pnl(-310.0)
    approved, _ = rm.check_order("SPY", qty=10, side="buy", notional_usd=5000.0)
    assert approved is False


def test_exit_order_passes_when_halted(rm):
    rm.emergency_halt("test halt")
    approved, _ = rm.check_order("SPY", qty=10, side="sell", notional_usd=5000.0, is_exit=True)
    assert approved is True


def test_max_open_positions_rejection(rm, mock_alpaca):
    mock_alpaca.get_positions.return_value = [MagicMock()]
    approved, reason = rm.check_order("SPY", qty=10, side="buy", notional_usd=5000.0)
    assert approved is False
    assert "position" in reason.lower()


def test_vix_emergency_halt_closes_positions(rm, mock_order_manager):
    rm.emergency_halt("VIX spike to 65")
    mock_order_manager.close_all_positions.assert_called_once()
    assert rm.is_halted is True


def test_insufficient_buying_power_rejection(rm, mock_alpaca):
    mock_alpaca.get_buying_power.return_value = 100.0
    approved, reason = rm.check_order("SPY", qty=10, side="buy", notional_usd=6000.0)
    assert approved is False
    assert "buying power" in reason.lower()


def test_position_sizing_normal_vol(rm):
    qty = rm.calculate_position_size(equity=20000.0, current_price=600.0, daily_vol=0.01, vix_spot=18.0)
    assert qty > 0 and isinstance(qty, int)


def test_position_sizing_elevated_vix_increases_size(rm):
    qty_normal = rm.calculate_position_size(20000.0, 600.0, 0.01, vix_spot=18.0)
    qty_elevated = rm.calculate_position_size(20000.0, 600.0, 0.01, vix_spot=45.0)
    assert qty_elevated >= qty_normal


def test_position_sizing_returns_zero_for_tiny_equity(rm):
    assert rm.calculate_position_size(10.0, 600.0, 0.01, 18.0) == 0


def test_session_summary_keys(rm):
    summary = rm.get_session_summary()
    for key in ["session_pnl", "trade_count", "is_halted", "session_start_equity"]:
        assert key in summary


def test_register_entry_records_position_state(rm):
    rm.register_entry("SPY", "buy", 500.0, 3)
    assert rm.current_position_symbol == "SPY"
    assert rm.current_position_side == "long"
    assert rm.current_position_entry_price == 500.0
    assert rm.current_position_qty == 3
    assert rm.current_unrealized_pnl_usd == 0.0


def test_clear_entry_resets_position_state(rm):
    rm.register_entry("SPY", "short", 500.0, 2)
    rm.clear_entry("SPY")
    assert rm.current_position_symbol is None
    assert rm.current_position_side is None
    assert rm.current_position_entry_price is None
    assert rm.current_position_qty == 0
    assert rm.current_unrealized_pnl_usd == 0.0


def test_update_unrealized_long_positive_when_price_above_entry(rm):
    rm.register_entry("SPY", "long", 500.0, 2)
    rm.update_unrealized(505.0)
    assert rm.current_unrealized_pnl_usd == 10.0


def test_update_unrealized_short_positive_when_price_below_entry(rm):
    rm.register_entry("SPY", "short", 500.0, 2)
    rm.update_unrealized(495.0)
    assert rm.current_unrealized_pnl_usd == 10.0


def test_hard_stop_long_triggers_when_price_below_entry_minus_pct(rm, mock_order_manager):
    rm.config["risk_manager"]["hard_stop_pct"] = 1.0
    rm.register_entry("SPY", "long", 500.0, 1)
    breached, reason = rm.check_hard_stop(494.99)
    assert breached is True
    assert reason == "hard_stop"
    mock_order_manager.close_all_positions.assert_called_once()
    assert rm.current_position_entry_price is None
    assert rm.is_halted is False


def test_hard_stop_not_triggered_within_band(rm, mock_order_manager):
    rm.config["risk_manager"]["hard_stop_pct"] = 1.0
    rm.register_entry("SPY", "long", 500.0, 1)
    breached, reason = rm.check_hard_stop(495.5)
    assert breached is False
    assert reason == ""
    mock_order_manager.close_all_positions.assert_not_called()


def test_hard_stop_disabled_when_pct_is_none(rm, mock_order_manager):
    rm.config["risk_manager"]["hard_stop_pct"] = None
    rm.register_entry("SPY", "long", 500.0, 1)
    breached, reason = rm.check_hard_stop(490.0)
    assert breached is False
    assert reason == ""
    mock_order_manager.close_all_positions.assert_not_called()


def test_unrealized_pnl_included_in_daily_loss_check(rm):
    rm.register_entry("SPY", "long", 500.0, 2)
    rm.update_unrealized(250.0)
    breached, reason = rm.check_daily_loss_intraday()
    assert breached is True
    assert reason == "daily_loss_intraday"
    assert rm.is_halted is True
