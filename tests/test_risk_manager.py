from __future__ import annotations

from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import MagicMock

import config
from core.order_constraints import round_crypto_qty
from risk_manager import (
    CircuitBreaker,
    PortfolioState,
    PositionState,
    RISK_REJECT_DAILY_HALT,
    RISK_REJECT_EXPOSURE_LIMIT,
    RISK_REJECT_FEE_EDGE,
    RISK_REJECT_INVALID_STOP_LOSS,
    RISK_REJECT_MAX_DRAWDOWN_HALT,
    RISK_REJECT_POSITION_SIZE_ZERO,
    RISK_REJECT_TAKE_PROFIT_BELOW_FEE_FLOOR,
    RISK_REJECT_TRADE_COUNT_LIMIT,
    RISK_REJECT_UNKNOWN,
    RiskManager,
)


def _signal(**overrides):
    base = {
        "symbol": "AAPL",
        "direction": "LONG",
        "entry_price": 100.0,
        "stop_loss": 98.0,
        "position_size_pct": 0.15,
        "leverage": 1.25,
        "regime_name": "LOW_VOL",
        "regime_probability": 0.8,
        "metadata": {"sector": "Technology", "rolling_correlation_60d": 0.4},
    }
    base.update(overrides)
    return SimpleNamespace(**base)


def _state(**overrides):
    base = {
        "equity": 100_000.0,
        "cash": 30_000.0,
        "buying_power": 100_000.0,
        "positions": [],
        "daily_pnl": 0.0,
        "weekly_pnl": 0.0,
        "peak_equity": 100_000.0,
        "drawdown": 0.0,
        "flicker_change_count": 0,
        "flicker_rate": 0.0,
        "daily_trades_count": 0,
        "recent_signals": [],
    }
    base.update(overrides)
    return PortfolioState(**base)


def test_requires_stop_loss():
    rm = RiskManager(notifier=MagicMock())
    decision = rm.validate_signal(_signal(stop_loss=None), _state())
    assert decision.approved is False
    assert "Missing stop loss" in (decision.rejection_reason or "")
    assert decision.rejection_code == RISK_REJECT_INVALID_STOP_LOSS


def test_rejects_high_correlation():
    rm = RiskManager(notifier=MagicMock())
    decision = rm.validate_signal(_signal(metadata={"rolling_correlation_60d": 0.9}), _state())
    assert decision.approved is False
    assert "Correlation too high" in (decision.rejection_reason or "")
    assert decision.rejection_code == RISK_REJECT_EXPOSURE_LIMIT


def test_reduces_size_on_correlation_above_reduce():
    rm = RiskManager(notifier=MagicMock())
    decision = rm.validate_signal(_signal(metadata={"rolling_correlation_60d": 0.75}), _state())
    assert decision.approved is True
    assert "size_reduced_for_correlation" in decision.modifications


def test_blocks_duplicate_signal_within_window():
    rm = RiskManager(notifier=MagicMock())
    recent = [
        {
            "symbol": "AAPL",
            "direction": "LONG",
            "timestamp": datetime.now(timezone.utc),
        }
    ]
    decision = rm.validate_signal(_signal(), _state(recent_signals=recent))
    assert decision.approved is False
    assert "Duplicate signal" in (decision.rejection_reason or "")
    assert decision.rejection_code == RISK_REJECT_TRADE_COUNT_LIMIT


def test_circuit_breaker_peak_halt_writes_lock_and_rejects(tmp_path):
    notifier = MagicMock()
    cb = CircuitBreaker(notifier=notifier, lock_file_path=str(tmp_path / "trading_halted.lock"))
    rm = RiskManager(notifier=notifier, circuit_breaker=cb)

    state = _state(equity=89_000.0, peak_equity=100_000.0)
    decision = rm.validate_signal(_signal(), state)

    assert decision.approved is False
    assert "Peak drawdown halt active" in (decision.rejection_reason or "")
    assert decision.rejection_code == RISK_REJECT_MAX_DRAWDOWN_HALT
    assert (tmp_path / "trading_halted.lock").exists()
    notifier.notify_circuit_breaker.assert_called()


def test_peak_equity_is_high_water_mark(tmp_path):
    """Circuit breaker peak tier uses ``PortfolioState.peak_equity`` (high-water), not prior-day last_equity."""
    notifier = MagicMock()
    cb = CircuitBreaker(notifier=notifier, lock_file_path=str(tmp_path / "peak_halt.lock"))
    rm = RiskManager(notifier=notifier, circuit_breaker=cb)
    state = _state(equity=85_000.0, peak_equity=100_000.0)
    decision = rm.validate_signal(_signal(), state)
    assert decision.approved is False
    assert "Peak" in (decision.rejection_reason or "")
    assert decision.rejection_code == RISK_REJECT_MAX_DRAWDOWN_HALT


def test_leverage_forced_to_one_when_three_positions_open():
    rm = RiskManager(notifier=MagicMock())
    positions = [
        PositionState(symbol="MSFT", market_value=5_000.0),
        PositionState(symbol="NVDA", market_value=5_000.0),
        PositionState(symbol="AMZN", market_value=5_000.0),
    ]
    decision = rm.validate_signal(_signal(leverage=1.25), _state(positions=positions))
    assert decision.approved is True
    assert abs(decision.modified_signal.leverage - 1.0) < 1e-9


def test_crypto_rejects_short(monkeypatch):
    monkeypatch.setattr("risk_manager.config.is_crypto_market", lambda: True)
    rm = RiskManager(notifier=MagicMock())
    decision = rm.validate_signal(_signal(direction="SHORT"), _state())
    assert decision.approved is False
    assert "long-only" in (decision.rejection_reason or "").lower()
    assert decision.rejection_code == RISK_REJECT_UNKNOWN


def test_fee_edge_rejects_take_profit_too_close():
    rm = RiskManager(notifier=MagicMock())
    sig = _signal(
        entry_price=100.0,
        stop_loss=99.0,
        take_profit=100.1,
        metadata={
            "expected_edge_pct": 0.02,
            "estimated_round_trip_fee_pct": 0.005,
        },
    )
    decision = rm.validate_signal(sig, _state())
    assert decision.approved is False
    assert "fee_edge" in (decision.rejection_reason or "")
    assert decision.rejection_code == RISK_REJECT_TAKE_PROFIT_BELOW_FEE_FLOOR


def test_fee_edge_rejects_expected_edge_below_threshold():
    rm = RiskManager(notifier=MagicMock())
    sig = _signal(
        entry_price=100.0,
        stop_loss=99.0,
        take_profit=101.0,
        metadata={
            "expected_edge_pct": 0.002,
            "estimated_round_trip_fee_pct": 0.005,
        },
    )
    decision = rm.validate_signal(sig, _state())
    assert decision.approved is False
    assert "expected edge" in (decision.rejection_reason or "")
    assert decision.rejection_code == RISK_REJECT_FEE_EDGE


def test_daily_trade_limit_maps_to_trade_count_code():
    rm = RiskManager(notifier=MagicMock())
    decision = rm.validate_signal(_signal(), _state(daily_trades_count=10_000))
    assert decision.approved is False
    assert decision.rejection_code == RISK_REJECT_TRADE_COUNT_LIMIT


def test_exposure_limit_maps_to_exposure_code():
    rm = RiskManager(notifier=MagicMock())
    state = _state(
        positions=[PositionState(symbol="AAPL", market_value=200_000.0)],
        equity=100_000.0,
    )
    decision = rm.validate_signal(_signal(position_size_pct=0.2), state)
    assert decision.approved is False
    assert decision.rejection_code == RISK_REJECT_EXPOSURE_LIMIT


def test_unknown_code_fallback_on_reject_helper():
    rm = RiskManager(notifier=MagicMock())
    decision = rm._reject(_signal(), "test unknown fallback", code="")  # pylint: disable=protected-access
    assert decision.approved is False
    assert decision.rejection_code == RISK_REJECT_UNKNOWN


def test_daily_halt_maps_to_daily_halt_code():
    notifier = MagicMock()
    cb = CircuitBreaker(notifier=notifier)
    cb.update(100_000.0)
    rm = RiskManager(notifier=notifier, circuit_breaker=cb)
    decision = rm.validate_signal(_signal(), _state(equity=90_000.0, peak_equity=90_000.0))
    assert decision.approved is False
    assert decision.rejection_code == RISK_REJECT_DAILY_HALT


def _pin_crypto_order_defaults(monkeypatch):
    monkeypatch.setattr("risk_manager.config.is_crypto_market", lambda: True)
    monkeypatch.setattr(config.RISK, "fractional_shares", True, raising=False)
    monkeypatch.setattr(config.RISK, "crypto_min_notional_usd", 10.0, raising=False)
    monkeypatch.setattr(config.RISK, "crypto_qty_precision", 9, raising=False)
    monkeypatch.setattr(
        config.RISK,
        "crypto_min_trade_increment_by_symbol",
        {"BTC/USD": 0.0001},
        raising=False,
    )


def test_crypto_btc_60usd_notional_passes_min_order_checks(monkeypatch):
    _pin_crypto_order_defaults(monkeypatch)
    rm = RiskManager(notifier=MagicMock())
    cases = (
        (65_000.0, 0.000923),
        (80_000.0, 0.000750),
        (100_000.0, 0.000600),
        (116_000.0, 0.000517),
    )
    for price, expected_qty_6dp in cases:
        decision = rm.validate_signal(
            _signal(
                symbol="BTC/USD",
                entry_price=price,
                stop_loss=price * 0.99,
                position_size_pct=0.03,
                leverage=1.0,
            ),
                _state(equity=2000.0, cash=2000.0, buying_power=2000.0, peak_equity=2000.0),
        )
        assert decision.approved is True, f"{price} rejected: {decision.rejection_reason}"
        assert round(float(decision.modified_signal.qty), 6) == expected_qty_6dp


def test_crypto_notional_below_10usd_rejects_with_specific_reason(monkeypatch):
    _pin_crypto_order_defaults(monkeypatch)
    rm = RiskManager(notifier=MagicMock())
    decision = rm.validate_signal(
        _signal(
            symbol="BTC/USD",
            entry_price=100_000.0,
            stop_loss=99_000.0,
            position_size_pct=0.004,
            leverage=1.0,
        ),
        _state(equity=2000.0, cash=2000.0, buying_power=2000.0, peak_equity=2000.0),
    )
    assert decision.approved is False
    assert decision.rejection_code == RISK_REJECT_POSITION_SIZE_ZERO
    assert "notional below crypto minimum" in (decision.rejection_reason or "").lower()


def test_crypto_unknown_symbol_still_enforces_notional_minimum(monkeypatch):
    _pin_crypto_order_defaults(monkeypatch)
    rm = RiskManager(notifier=MagicMock())
    decision = rm.validate_signal(
        _signal(
            symbol="FOO/USD",
            entry_price=25_000.0,
            stop_loss=24_900.0,
            position_size_pct=0.004,
            leverage=1.0,
        ),
        _state(equity=2000.0, cash=2000.0, buying_power=2000.0, peak_equity=2000.0),
    )
    assert decision.approved is False
    assert decision.rejection_code == RISK_REJECT_POSITION_SIZE_ZERO
    assert "notional below crypto minimum" in (decision.rejection_reason or "").lower()


def test_round_crypto_qty_floors_instead_of_rounding_up():
    raw_qty = 0.1234567899
    rounded_qty = round_crypto_qty(raw_qty, precision=9)
    assert rounded_qty == 0.123456789
    assert rounded_qty <= raw_qty

