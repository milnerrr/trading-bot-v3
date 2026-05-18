"""End-to-end fractional sizing and execution tests (P0).

Covers the regression the audit identified:
- `Signal` from regime strategies has no `qty`/`notional` -> `BrokerOrderExecutor`
  used to raise `ValueError("Signal missing qty/shares/notional")`.

These tests pin down:
1. `RiskManager.validate_signal` stamps `qty` and `notional` on the approved signal.
2. The fractional path uses a simple `MarketOrderRequest` with DAY TIF (no bracket /
   GTC stop / limit) and registers a soft stop.
3. The whole-share path still selects the limit-first + GTC-stop flow.
4. The backtester at $2k initial capital produces a non-zero fractional position on
   a high-priced symbol.
"""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
from alpaca.trading.enums import OrderSide, OrderStatus, OrderType, TimeInForce
from alpaca.trading.requests import (
    LimitOrderRequest,
    MarketOrderRequest,
    StopOrderRequest,
)

import config
from broker.order_executor import BrokerOrderExecutor, _is_fractional_qty
from risk_manager import PortfolioState, RiskManager


# ---- helpers ----------------------------------------------------------------


def _signal(**overrides):
    base = dict(
        symbol="SPY",
        direction="LONG",
        confidence=0.8,
        entry_price=500.0,
        stop_loss=480.0,
        position_size_pct=0.15,
        leverage=1.0,
        regime_name="LOW_VOL",
        regime_probability=0.8,
        metadata={"sector": "ETF", "rolling_correlation_60d": 0.4},
    )
    base.update(overrides)
    return SimpleNamespace(**base)


def _state(equity: float = 2000.0, **overrides) -> PortfolioState:
    base = dict(
        equity=equity,
        cash=equity,
        buying_power=equity * 2,
        positions=[],
        daily_pnl=0.0,
        weekly_pnl=0.0,
        peak_equity=equity,
        drawdown=0.0,
        flicker_change_count=0,
        flicker_rate=0.0,
        daily_trades_count=0,
        recent_signals=[],
    )
    base.update(overrides)
    return PortfolioState(**base)


# ---- P0-1: RiskManager wires qty + notional ---------------------------------


def _pin_risk_defaults(monkeypatch):
    """Pin every RISK field the sizing math depends on so the test is fully
    deterministic regardless of prior tests mutating config state, of env
    differences (ASSET_MARKET, LIVE_CAPITAL_USD, ...), or of the developer
    editing config defaults. Uses monkeypatch so each value is auto-restored
    at teardown.
    """
    monkeypatch.setattr(config.RISK, "fractional_shares", True, raising=False)
    monkeypatch.setattr(config.RISK, "fractional_min_qty", 0.001, raising=False)
    monkeypatch.setattr(config.RISK, "max_risk_per_trade", 0.01, raising=False)
    monkeypatch.setattr(config.RISK, "max_single_position", 0.15, raising=False)
    monkeypatch.setattr(config.RISK, "max_exposure", 0.80, raising=False)
    monkeypatch.setattr(config.RISK, "min_cash_buffer", 0.20, raising=False)
    monkeypatch.setattr(config.RISK, "min_position_usd", 20.0, raising=False)
    monkeypatch.setattr(config.RISK, "correlation_reduce", 0.70, raising=False)
    monkeypatch.setattr(config.RISK, "correlation_reject", 0.85, raising=False)
    monkeypatch.setattr(config.RISK, "correlation_size_reduction_mult", 0.50, raising=False)
    monkeypatch.setattr(config.RISK, "max_daily_trades", 20, raising=False)
    monkeypatch.setattr(config.RISK, "max_concurrent", 5, raising=False)
    monkeypatch.setattr(config.RISK, "max_sector_exposure", 0.30, raising=False)
    monkeypatch.setattr(config.RISK, "daily_dd_reduce", 0.02, raising=False)
    monkeypatch.setattr(config.RISK, "daily_dd_halt", 0.03, raising=False)
    monkeypatch.setattr(config.RISK, "weekly_dd_reduce", 0.05, raising=False)
    monkeypatch.setattr(config.RISK, "weekly_dd_halt", 0.07, raising=False)
    monkeypatch.setattr(config.RISK, "max_dd_from_peak", 0.10, raising=False)
    monkeypatch.setattr(config.RISK, "duplicate_signal_window_seconds", 60, raising=False)


def test_validate_signal_stamps_qty_and_notional_for_fractional_account(monkeypatch):
    """Reproduces the audit bug: prior behaviour produced an approved signal with
    no `qty`/`notional`. RiskManager must now stamp both fields end-to-end.

    All RISK fields the sizing math depends on are pinned so this test does not
    drift if some other test mutates ``config.RISK.*`` and forgets to restore.
    """
    _pin_risk_defaults(monkeypatch)
    rm = RiskManager(notifier=MagicMock())
    decision = rm.validate_signal(_signal(), _state(equity=2000.0))
    assert decision.approved is True, decision.rejection_reason
    out = decision.modified_signal
    assert getattr(out, "qty", None) is not None
    assert getattr(out, "notional", None) is not None
    assert out.qty > 0
    # At $2k equity * 15% (regime cap binds; pos_pct_from_risk = 0.25)
    # / $500 SPY = 0.6 shares.
    assert 0.4 < float(out.qty) < 1.0, (
        f"Expected ~0.6 shares; got qty={out.qty} position_size_pct={out.position_size_pct}"
    )
    assert float(out.notional) <= 2000.0 * 0.15 + 1e-6


def test_validate_signal_whole_share_mode_rejects_zero_qty_for_spy_at_2k(monkeypatch):
    _pin_risk_defaults(monkeypatch)
    monkeypatch.setattr(config.RISK, "fractional_shares", False, raising=False)
    rm = RiskManager(notifier=MagicMock())
    decision = rm.validate_signal(_signal(), _state(equity=2000.0))
    assert decision.approved is False
    assert (
        "zero" in (decision.rejection_reason or "").lower()
        or "minimum" in (decision.rejection_reason or "").lower()
    )


def test_validate_signal_whole_share_mode_floors_qty_on_affordable_symbol(monkeypatch):
    _pin_risk_defaults(monkeypatch)
    monkeypatch.setattr(config.RISK, "fractional_shares", False, raising=False)
    rm = RiskManager(notifier=MagicMock())
    # NVDA-like price; with $30k equity and 15% cap -> $4500 -> 32 shares at $140
    decision = rm.validate_signal(
        _signal(symbol="NVDA", entry_price=140.0, stop_loss=130.0),
        _state(equity=30000.0),
    )
    assert decision.approved is True, decision.rejection_reason
    q = float(decision.modified_signal.qty)
    assert q == float(int(q))
    assert q >= 1.0


# ---- P0-2: executor routes fractional through market+DAY simple --------------


def _make_executor():
    alpaca = MagicMock()
    ex = BrokerOrderExecutor(alpaca_client=alpaca)
    ex.client = MagicMock()
    return ex


def test_fractional_qty_uses_market_day_simple_order(monkeypatch):
    # Pin equities so the test result doesn't flip on a developer shell where
    # ASSET_MARKET=crypto is exported (in which case TIF would be IOC).
    monkeypatch.setattr("broker.order_executor.config.is_crypto_market", lambda: False)
    ex = _make_executor()
    submitted = MagicMock()
    submitted.id = "ord-frac-1"
    ex.client.submit_order.return_value = submitted
    filled = MagicMock(
        status=OrderStatus.FILLED, filled_qty="0.6", filled_avg_price="500.0"
    )
    with patch.object(ex, "_await_fill", return_value=filled):
        sig = SimpleNamespace(
            symbol="SPY",
            direction=SimpleNamespace(value="LONG"),
            entry_price=500.0,
            stop_loss=480.0,
            qty=0.6,
            notional=300.0,
            fractional=True,
        )
        result = ex.submit_order(sig, retry_market=False)
    assert result.status == "filled"
    assert result.approved is True
    # Exactly one submit_order call — no bracket, no GTC stop
    assert ex.client.submit_order.call_count == 1
    req = ex.client.submit_order.call_args[0][0]
    assert isinstance(req, MarketOrderRequest)
    assert req.type == OrderType.MARKET
    assert req.time_in_force == TimeInForce.DAY
    # Soft stop registered
    assert "SPY" in ex.soft_stops
    assert ex.soft_stops["SPY"]["stop"] == pytest.approx(480.0)


def test_fractional_buy_with_notional_uses_notional_field():
    ex = _make_executor()
    submitted = MagicMock(id="ord-not-1")
    ex.client.submit_order.return_value = submitted
    filled = MagicMock(
        status=OrderStatus.FILLED, filled_qty="0.6", filled_avg_price="500.0"
    )
    with patch.object(ex, "_await_fill", return_value=filled):
        sig = SimpleNamespace(
            symbol="SPY",
            direction=SimpleNamespace(value="LONG"),
            entry_price=500.0,
            stop_loss=480.0,
            qty=0.6,
            notional=300.0,
            fractional=True,
        )
        ex.submit_order(sig, retry_market=False)
    req = ex.client.submit_order.call_args[0][0]
    # On the buy side with positive notional we prefer the notional API
    assert getattr(req, "notional", None) is not None
    assert float(req.notional) == pytest.approx(300.0)


def test_fractional_executor_avoids_bracket_and_gtc_paths():
    """Even when calling submit_bracket_order, a fractional qty must fall back to
    the market+DAY+soft-stop path."""
    ex = _make_executor()
    submitted = MagicMock(id="ord-frac-br")
    ex.client.submit_order.return_value = submitted
    filled = MagicMock(
        status=OrderStatus.FILLED, filled_qty="0.6", filled_avg_price="500.0"
    )
    with patch.object(ex, "_await_fill", return_value=filled):
        sig = SimpleNamespace(
            symbol="SPY",
            direction=SimpleNamespace(value="LONG"),
            entry_price=500.0,
            stop_loss=480.0,
            qty=0.6,
            notional=300.0,
            fractional=True,
            take_profit=510.0,
        )
        ex.submit_bracket_order(sig)
    # Only one call (market), not bracket
    assert ex.client.submit_order.call_count == 1
    req = ex.client.submit_order.call_args[0][0]
    assert isinstance(req, MarketOrderRequest)


def test_whole_share_signal_still_uses_limit_first_and_gtc_stop(monkeypatch):
    # Pin equities — on crypto, broker-side stops are not supported and the
    # protective leg becomes a soft stop instead.
    monkeypatch.setattr("broker.order_executor.config.is_crypto_market", lambda: False)
    ex = _make_executor()
    limit_order = MagicMock(id="lim-2")
    ex.client.submit_order.return_value = limit_order
    filled = MagicMock(
        status=OrderStatus.FILLED, filled_qty="10", filled_avg_price="100.0"
    )
    pos = MagicMock(qty="10")
    ex.client.get_open_position.return_value = pos
    ex.client.get_orders.return_value = []
    with patch.object(ex, "_await_fill", return_value=filled):
        sig = SimpleNamespace(
            symbol="NVDA",
            direction=SimpleNamespace(value="LONG"),
            entry_price=100.0,
            stop_loss=95.0,
            qty=10.0,
            notional=1000.0,
            fractional=False,
        )
        ex.submit_order(sig, retry_market=False)
    types = [c[0][0].type for c in ex.client.submit_order.call_args_list]
    assert OrderType.LIMIT in types
    assert OrderType.STOP in types
    # The whole-share path should NOT register a soft stop
    assert "NVDA" not in ex.soft_stops


def test_qty_from_signal_no_longer_throws_for_signals_with_qty():
    """The audit bug: live signals reached `_qty_from_signal` without qty and
    raised an uncaught ValueError. With P0-1 risk_manager stamps qty, so the
    executor should accept the signal and route normally."""
    ex = _make_executor()
    ex.client.submit_order.return_value = MagicMock(id="ord-1")
    with patch.object(ex, "_await_fill", return_value=None):
        sig = SimpleNamespace(
            symbol="SPY",
            direction=SimpleNamespace(value="LONG"),
            entry_price=500.0,
            stop_loss=480.0,
            qty=0.6,
            notional=300.0,
            fractional=True,
        )
        # Should not raise even when the fill doesn't confirm.
        result = ex.submit_order(sig, retry_market=False)
    assert result.reason != "Signal missing qty/shares/notional"


def test_qty_from_signal_explicit_no_qty_returns_rejection_not_exception():
    """Defensive: even if upstream forgets to stamp qty, the executor must return
    a rejected ExecutionResult — not an uncaught ValueError that would trip the
    kill switch."""
    ex = _make_executor()
    sig = SimpleNamespace(
        symbol="SPY",
        direction=SimpleNamespace(value="LONG"),
        entry_price=500.0,
        stop_loss=480.0,
    )
    result = ex.submit_order(sig, retry_market=False)
    assert result.approved is False
    assert "missing" in (result.reason or "").lower()


# ---- P0-3: soft stop evaluation closes fractional positions on breach -------


def test_soft_stop_triggers_close_on_breach():
    ex = _make_executor()
    ex.soft_stops["SPY"] = {
        "stop": 480.0,
        "qty": 0.6,
        "side": "long",
        "entry_price": 500.0,
        "trade_id": "t1",
    }
    # Simulate price drop below stop
    out = ex.evaluate_soft_stops({"SPY": 479.0})
    # Soft-stop evaluator now distinguishes stop vs take-profit closes (P0-1/P0-2).
    assert out.get("SPY") in {"closed", "closed_stop"}
    ex.client.close_position.assert_called_with("SPY")
    assert "SPY" not in ex.soft_stops


def test_soft_stop_no_action_when_price_above_stop():
    ex = _make_executor()
    ex.soft_stops["SPY"] = {
        "stop": 480.0,
        "qty": 0.6,
        "side": "long",
        "entry_price": 500.0,
        "trade_id": "t1",
    }
    out = ex.evaluate_soft_stops({"SPY": 495.0})
    assert out.get("SPY") == "miss"
    assert "SPY" in ex.soft_stops
    ex.client.close_position.assert_not_called()


def test_modify_stop_routes_to_soft_stop_when_registered():
    ex = _make_executor()
    ex.soft_stops["SPY"] = {
        "stop": 480.0,
        "qty": 0.6,
        "side": "long",
        "entry_price": 500.0,
        "trade_id": "t1",
    }
    ok = ex.modify_stop("SPY", 490.0)
    assert ok is True
    assert ex.soft_stops["SPY"]["stop"] == pytest.approx(490.0)
    # widening should be ignored
    assert ex.modify_stop("SPY", 470.0) is False


# ---- helper unit ------------------------------------------------------------


def test_is_fractional_qty_detects_floats():
    assert _is_fractional_qty(0.6) is True
    assert _is_fractional_qty(1.5) is True
    assert _is_fractional_qty(1.0) is False
    assert _is_fractional_qty(1) is False
    assert _is_fractional_qty(0) is False


# ---- P0-4: backtester at $2k produces fractional sizing ---------------------


def test_backtester_exec_rebalance_fractional_at_2k():
    from backtest.backtester import AllocationBacktester

    bt = AllocationBacktester(initial_capital=2000.0, fractional_shares=True)
    cash, shares, meta = bt._exec_rebalance(
        cash=2000.0, shares=0.0, price=500.0, target_alloc=0.15
    )
    # 2000 * 0.15 / 500 = 0.6 shares
    assert shares > 0.0
    assert shares < 1.0
    assert isinstance(shares, float)
    assert meta["target_shares"] == pytest.approx(0.6, abs=0.01)


def test_backtester_exec_rebalance_whole_share_mode_truncates_to_zero():
    from backtest.backtester import AllocationBacktester

    bt = AllocationBacktester(initial_capital=2000.0, whole_shares_only=True)
    cash, shares, meta = bt._exec_rebalance(
        cash=2000.0, shares=0.0, price=500.0, target_alloc=0.15
    )
    # Whole-share mode collapses to 0 — this is the documented audit problem.
    assert shares == 0.0
    assert meta["delta_shares"] == 0.0


def test_backtester_default_uses_config_fractional_flag(monkeypatch):
    from backtest.backtester import AllocationBacktester

    monkeypatch.setattr(config.BACKTEST, "fractional_shares", True, raising=False)
    bt = AllocationBacktester(initial_capital=2000.0)
    assert bt.fractional_shares is True
    monkeypatch.setattr(config.BACKTEST, "fractional_shares", False, raising=False)
    bt2 = AllocationBacktester(initial_capital=2000.0)
    assert bt2.fractional_shares is False
