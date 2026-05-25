"""Tests for broker/position_manager.py — REST reconciliation."""

from unittest.mock import MagicMock

from broker.position_manager import BrokerPositionManager


def test_reconcile_from_broker_reloads_from_api():
    alpaca = MagicMock()
    pos = MagicMock()
    pos.symbol = "BTC/USD"
    pos.qty = "0.01"
    pos.avg_entry_price = "80000"
    pos.current_price = "80100"
    pos.unrealized_pl = "1.5"
    alpaca.get_positions.return_value = [pos]

    mgr = BrokerPositionManager.__new__(BrokerPositionManager)
    mgr.alpaca = alpaca
    mgr.circuit_breaker = MagicMock()
    mgr.notifier = None
    mgr.trade_logger = None
    mgr.positions = {}
    mgr._ws_thread = None
    mgr._stream = None

    BrokerPositionManager._replace_positions_from_broker(mgr)
    assert len(mgr.positions) == 1
    assert "BTC/USD" in mgr.positions
    assert mgr.positions["BTC/USD"].qty == 0.01
