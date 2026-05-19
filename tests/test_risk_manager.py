from __future__ import annotations

from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import MagicMock

from risk_manager import CircuitBreaker, PortfolioState, PositionState, RiskManager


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


def test_rejects_high_correlation():
    rm = RiskManager(notifier=MagicMock())
    decision = rm.validate_signal(_signal(metadata={"rolling_correlation_60d": 0.9}), _state())
    assert decision.approved is False
    assert "Correlation too high" in (decision.rejection_reason or "")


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


def test_circuit_breaker_peak_halt_writes_lock_and_rejects(tmp_path):
    notifier = MagicMock()
    cb = CircuitBreaker(notifier=notifier, lock_file_path=str(tmp_path / "trading_halted.lock"))
    rm = RiskManager(notifier=notifier, circuit_breaker=cb)

    state = _state(equity=89_000.0, peak_equity=100_000.0)
    decision = rm.validate_signal(_signal(), state)

    assert decision.approved is False
    assert "Peak drawdown halt active" in (decision.rejection_reason or "")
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

