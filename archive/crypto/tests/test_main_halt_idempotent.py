"""Circuit-breaker flatten runs once per halt tier latch (P0-6)."""

from types import SimpleNamespace
from unittest.mock import MagicMock

from risk_manager import CircuitBreakerStatus

from main import TradingSystem


def test_close_all_positions_once_per_halt_latch():
    ts = TradingSystem.__new__(TradingSystem)
    ts.dry_run = False
    ts.order_executor = MagicMock()
    ts.event_notifier = MagicMock()
    ts._monitoring_context = MagicMock(return_value=MagicMock())
    ts.risk_manager = MagicMock()
    status = CircuitBreakerStatus(peak_halt_active=True)
    ts.risk_manager.circuit_breaker.check = MagicMock(return_value=status)
    ts._build_portfolio_state = MagicMock(return_value=MagicMock(equity=100_000.0, drawdown=0.15))
    ts._last_halt_flatten_key = None
    regime = SimpleNamespace(label="NEUTRAL")
    TradingSystem._run_circuit_breaker_check(ts, regime)
    TradingSystem._run_circuit_breaker_check(ts, regime)
    assert ts.order_executor.close_all_positions.call_count == 1


def test_halt_latch_key_sorts_tiers():
    ts = TradingSystem.__new__(TradingSystem)
    st = CircuitBreakerStatus(daily_halt_active=True, weekly_halt_active=True, peak_halt_active=False)
    assert TradingSystem._halt_latch_key(ts, st) == "daily_halt|weekly_halt"
