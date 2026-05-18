"""Tests for the P0/P1/P2 audit fixes.

Covers: self-heal trailing stop, soft TP firing, journal order_id persistence,
cancel/reject hook, HMM meta extras, backtester exit fills + commission_pct.
"""

from __future__ import annotations

import json
import os
import sqlite3
import tempfile
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from typing import Any, Dict, List, Optional
from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import pytest

import config
from broker.order_executor import BrokerOrderExecutor
from broker.position_manager import BrokerPositionManager
from core.regime_strategies import Direction
from logger import TradeLogger
from hmm_engine import VolatilityHmmEngine
from data.feature_engineering import build_hmm_feature_matrix, dropna_features_and_return


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _signal(symbol: str = "AAPL", direction: Direction = Direction.LONG,
            qty: float = 10.0, entry: float = 100.0, stop: float = 95.0,
            take_profit: Optional[float] = 110.0, fractional: bool = False) -> SimpleNamespace:
    return SimpleNamespace(
        symbol=symbol,
        direction=direction,
        side=direction.value.lower(),
        qty=qty,
        notional=qty * entry,
        entry_price=entry,
        stop_loss=stop,
        take_profit=take_profit,
        fractional=fractional,
        strategy_name="test",
        confidence=0.7,
    )


def _executor(client_mock: Any) -> BrokerOrderExecutor:
    """Build a BrokerOrderExecutor with the Alpaca client wholesale-replaced."""
    e = BrokerOrderExecutor.__new__(BrokerOrderExecutor)
    e.alpaca = SimpleNamespace(client=client_mock)
    e.client = client_mock
    e.limit_offset_pct = 0.001
    e.limit_timeout_seconds = 30.0
    e.trade_registry = {}
    e.soft_stops = {}
    return e


# ---------------------------------------------------------------------------
# P0-3: self-heal trailing stop
# ---------------------------------------------------------------------------


def test_modify_stop_self_heals_when_no_open_stop(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(config, "ASSET_MARKET", "equities")
    monkeypatch.setattr(config, "is_crypto_market", lambda: False)

    client = MagicMock()
    pos = SimpleNamespace(qty=10.0)  # whole-share, long
    client.get_open_position.return_value = pos
    client.get_orders.return_value = []  # no open stop
    submitted: List[Any] = []
    client.submit_order.side_effect = lambda req: submitted.append(req) or SimpleNamespace(id="OID1")

    ex = _executor(client)
    ok = ex.modify_stop("AAPL", 99.0)
    assert ok is True
    # A new StopOrderRequest must have been submitted with the new stop.
    assert len(submitted) == 1
    req = submitted[0]
    assert float(req.stop_price) == pytest.approx(99.0)


def test_modify_stop_self_heal_skips_when_no_position(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(config, "ASSET_MARKET", "equities")
    monkeypatch.setattr(config, "is_crypto_market", lambda: False)

    client = MagicMock()
    client.get_open_position.side_effect = Exception("no position")
    ex = _executor(client)
    ok = ex.modify_stop("AAPL", 99.0)
    assert ok is False


# ---------------------------------------------------------------------------
# P0-1 + P0-2: soft-stop now tracks TP and fires on it
# ---------------------------------------------------------------------------


def test_soft_stop_register_includes_take_profit(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(config, "ASSET_MARKET", "crypto")
    monkeypatch.setattr(config, "is_crypto_market", lambda: True)
    ex = _executor(MagicMock())
    sig = _signal(symbol="BTC/USD", take_profit=120.0, fractional=True)
    ex._register_soft_stop(sig, filled_qty=0.5, entry_price=100.0, trade_id="T1")
    assert "BTC/USD" in ex.soft_stops
    entry = ex.soft_stops["BTC/USD"]
    assert entry["take_profit"] == 120.0
    assert entry["stop"] == 95.0


def test_evaluate_soft_stops_fires_on_take_profit() -> None:
    client = MagicMock()
    client.close_position.return_value = SimpleNamespace()
    ex = _executor(client)
    ex.soft_stops["BTC/USD"] = {
        "stop": 95.0,
        "take_profit": 110.0,
        "qty": 0.5,
        "side": "long",
        "entry_price": 100.0,
        "trade_id": "T1",
    }
    res = ex.evaluate_soft_stops({"BTC/USD": 111.0})
    assert res["BTC/USD"] == "closed_tp"
    assert "BTC/USD" not in ex.soft_stops


def test_evaluate_soft_stops_fires_on_stop() -> None:
    client = MagicMock()
    client.close_position.return_value = SimpleNamespace()
    ex = _executor(client)
    ex.soft_stops["BTC/USD"] = {
        "stop": 95.0,
        "take_profit": 110.0,
        "qty": 0.5,
        "side": "long",
        "entry_price": 100.0,
        "trade_id": "T1",
    }
    res = ex.evaluate_soft_stops({"BTC/USD": 94.0})
    assert res["BTC/USD"] == "closed_stop"
    assert "BTC/USD" not in ex.soft_stops


def test_evaluate_soft_stops_misses_when_no_breach() -> None:
    client = MagicMock()
    ex = _executor(client)
    ex.soft_stops["X"] = {
        "stop": 95.0,
        "take_profit": 110.0,
        "qty": 1.0,
        "side": "long",
        "entry_price": 100.0,
        "trade_id": "T1",
    }
    res = ex.evaluate_soft_stops({"X": 100.0})
    assert res["X"] == "miss"
    assert "X" in ex.soft_stops


# ---------------------------------------------------------------------------
# P1-5: trade journal persists order_id / trade_id / asset_market
# ---------------------------------------------------------------------------


def test_journal_persists_order_id_and_trade_id(tmp_path: Any) -> None:
    db = str(tmp_path / "j.db")
    tl = TradeLogger(db_path=db)
    row_id = tl.log_entry(
        symbol="AAPL", entry_price=100.0, qty=10.0, side="long",
        stop=95.0, target=110.0,
        order_id="ORD-1", trade_id="TID-1", asset_market="equities",
    )
    with sqlite3.connect(db) as conn:
        conn.row_factory = sqlite3.Row
        row = conn.execute("SELECT * FROM trades WHERE id = ?", (row_id,)).fetchone()
    assert row is not None
    assert row["order_id"] == "ORD-1"
    assert row["trade_id"] == "TID-1"
    assert row["asset_market"] == "equities"


def test_journal_migrates_legacy_schema(tmp_path: Any) -> None:
    """A pre-fix DB without order_id should be migrated in place."""
    db = str(tmp_path / "legacy.db")
    legacy_schema = """
    CREATE TABLE trades (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        symbol TEXT NOT NULL,
        entry_time TEXT NOT NULL,
        entry_price REAL NOT NULL,
        qty REAL NOT NULL,
        side TEXT NOT NULL,
        stop REAL, target REAL, exit_time TEXT, exit_price REAL,
        pnl REAL, trigger_signals TEXT, sentiment_score REAL,
        is_day_trade INTEGER DEFAULT 0,
        status TEXT NOT NULL DEFAULT 'open'
    )
    """
    with sqlite3.connect(db) as conn:
        conn.execute(legacy_schema)
    # Constructing TradeLogger should migrate transparently.
    tl = TradeLogger(db_path=db)
    row_id = tl.log_entry(symbol="X", entry_price=1.0, qty=1.0, side="long",
                          stop=0.5, target=1.5, order_id="A", trade_id="B")
    with sqlite3.connect(db) as conn:
        cur = conn.execute("PRAGMA table_info(trades)")
        cols = {r[1] for r in cur.fetchall()}
    assert {"order_id", "trade_id", "asset_market"}.issubset(cols)
    assert row_id > 0


def test_journal_get_open_trade_by_order_id(tmp_path: Any) -> None:
    db = str(tmp_path / "j.db")
    tl = TradeLogger(db_path=db)
    tl.log_entry(symbol="X", entry_price=1.0, qty=1.0, side="long",
                 stop=0.5, target=1.5, order_id="ORD-7", trade_id="TID-7")
    found = tl.get_open_trade_by_order_id("ORD-7")
    assert found is not None
    assert found["symbol"] == "X"


# ---------------------------------------------------------------------------
# P1-6: cancel / reject handling
# ---------------------------------------------------------------------------


def test_mark_order_event_updates_registry() -> None:
    ex = _executor(MagicMock())
    sig = _signal()
    ex._register_trade("T1", sig, "ORD-1", "limit_submitted")
    tid = ex.mark_order_event("ORD-1", "rejected")
    assert tid == "T1"
    assert ex.trade_registry["T1"]["status"] == "rejected"
    assert "updated_at" in ex.trade_registry["T1"]


def test_handle_terminal_non_fill_logs_alert(tmp_path: Any) -> None:
    """The position manager's reject hook should update the journal."""
    db = str(tmp_path / "j.db")
    tl = TradeLogger(db_path=db)
    row_id = tl.log_entry(symbol="X", entry_price=1.0, qty=1.0, side="long",
                          stop=0.5, target=1.5, order_id="ORD-9", trade_id="TID-9")
    monitoring = MagicMock()
    fake_executor = MagicMock()
    fake_executor.mark_order_event.return_value = "TID-9"
    pm = BrokerPositionManager.__new__(BrokerPositionManager)
    pm.alpaca = SimpleNamespace(client=MagicMock())
    pm.client = pm.alpaca.client
    pm.circuit_breaker = MagicMock()
    pm.notifier = None
    pm.trade_logger = tl
    pm.order_executor = fake_executor
    pm.monitoring_logger = monitoring
    pm.positions = {}
    pm._stream = None
    pm._ws_thread = None

    data = SimpleNamespace(
        event="rejected",
        order=SimpleNamespace(symbol="X", id="ORD-9"),
        reason="insufficient buying power",
    )
    pm._handle_terminal_non_fill(data, "rejected")
    # Journal row status should be updated.
    with sqlite3.connect(db) as conn:
        conn.row_factory = sqlite3.Row
        row = conn.execute("SELECT status FROM trades WHERE id = ?", (row_id,)).fetchone()
    assert row["status"] == "rejected"
    fake_executor.mark_order_event.assert_called_once()
    monitoring.log_alert.assert_called_once()


# ---------------------------------------------------------------------------
# P1-7: HMM meta JSON includes training_symbol / asset_market
# ---------------------------------------------------------------------------


def test_hmm_meta_records_training_symbol_and_asset_market(tmp_path: Any) -> None:
    rng = np.random.default_rng(0)
    # Build a synthetic price series large enough to clear the feature warmup
    # (SMA200 + 252-bar z-score window) and still leave 100+ rows for the HMM.
    n = 800
    rets = rng.normal(0, 1, size=n)
    px = 100 * np.exp(np.cumsum(rets * 0.01))
    vols = rng.uniform(5e5, 2e6, size=n)
    idx = pd.date_range("2020-01-01", periods=n, freq="D", tz="UTC")
    df = pd.DataFrame({"open": px, "high": px * 1.005, "low": px * 0.995, "close": px, "volume": vols}, index=idx)
    Z, lr = build_hmm_feature_matrix(df, zscore_window=252)
    Z, lr = dropna_features_and_return(Z, lr)
    assert len(Z) >= 100
    eng = VolatilityHmmEngine(n_candidates=[3], n_init=1)
    eng.fit(Z.to_numpy(dtype=float), lr.to_numpy(dtype=float), min_train_bars_override=100)
    pkl = str(tmp_path / "vol.pkl")
    eng.save(pkl)
    meta_path = pkl.replace(".pkl", ".meta.json")
    assert os.path.isfile(meta_path)
    meta = json.loads(open(meta_path).read())
    assert "training_symbol" in meta
    assert "asset_market" in meta


# ---------------------------------------------------------------------------
# P1-8 + P1-9: backtester intra-bar exit fills + commission_pct
# ---------------------------------------------------------------------------


def test_backtester_exec_rebalance_applies_commission_pct() -> None:
    from backtest.backtester import AllocationBacktester
    bt = AllocationBacktester(commission_pct=0.002, cache_enabled=False)
    cash, shares, meta = bt._exec_rebalance(cash=1000.0, shares=0.0, price=100.0, target_alloc=0.5)
    # Notional = 500 -> commission = 1.0
    assert meta["commission_pct_applied"] == pytest.approx(0.002)
    assert meta["fees"] > 0.0


def test_backtester_exec_rebalance_forced_exit_price_uses_stop() -> None:
    from backtest.backtester import AllocationBacktester
    bt = AllocationBacktester(commission_pct=0.0, cache_enabled=False)
    # Long 10 shares at $100 -> bar prints low=$90, exit at stop=$92.
    cash_after, shares_after, meta = bt._exec_rebalance(
        cash=0.0, shares=10.0, price=90.0, target_alloc=0.0, forced_exec_price=92.0,
    )
    # delta = -10, exec_price = 92 * (1 - slippage_pct)
    assert shares_after == 0.0
    assert meta["exec_price"] < 92.0 + 1e-9
    assert meta["exec_price"] > 91.0


def test_backtester_simulate_exits_flag_records_in_metadata() -> None:
    from backtest.backtester import AllocationBacktester
    bt = AllocationBacktester(simulate_exits=False, cache_enabled=False)
    assert bt.simulate_exits is False
    bt2 = AllocationBacktester(simulate_exits=True, cache_enabled=False)
    assert bt2.simulate_exits is True
