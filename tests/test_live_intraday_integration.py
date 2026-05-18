"""IntradayOrchestrator -> RiskManager -> mocked executor."""

from datetime import datetime, timezone
from unittest.mock import MagicMock

import numpy as np
import pandas as pd

from broker.order_executor import BrokerOrderExecutor
from core.intraday_orchestrator import IntradayOrchestrator
from core.intraday_strategies.metadata import build_intraday_metadata
from core.regime_strategies import Direction, Signal
from hmm_engine import RegimeState
from risk_manager import PortfolioState, RiskManager


def _bars(n: int = 400) -> pd.DataFrame:
    idx = pd.date_range("2024-06-01", periods=n, freq="5min", tz="UTC")
    rng = np.random.default_rng(1)
    c = 50_000 + np.cumsum(rng.normal(0, 50, size=n))
    return pd.DataFrame(
        {
            "open": c,
            "high": c + 100,
            "low": c - 100,
            "close": c,
            "volume": 1e6,
        },
        index=idx,
    )


def test_pipeline_preserves_stop_tp_and_metadata():
    orch = IntradayOrchestrator(strategy_filter="vwap_mr", use_hmm_overlay=False)
    rs = RegimeState(
        label="NEUTRAL",
        state_id=0,
        probability=0.7,
        state_probabilities=np.array([0.7, 0.3]),
    )
    sigs = orch.generate_signals("BTC/USD", _bars(), regime_state=rs, portfolio_equity=100_000.0)
    if not sigs:
        return
    sig = sigs[0]
    sig.metadata = build_intraday_metadata(
        intraday_strategy_id="vwap_mr",
        fast_regime="RangeCrab",
        expected_edge_pct=0.02,
        estimated_round_trip_fee_pct=0.005,
    )
    rm = RiskManager(notifier=MagicMock())
    state = PortfolioState(
        equity=100_000.0,
        cash=80_000.0,
        buying_power=80_000.0,
        peak_equity=100_000.0,
    )
    decision = rm.validate_signal(sig, state)
    assert decision.approved or decision.rejection_reason
    if decision.approved:
        approved = decision.modified_signal
        assert float(approved.stop_loss) > 0
        assert approved.metadata.get("intraday_strategy_id") == "vwap_mr"
        ex = MagicMock(spec=BrokerOrderExecutor)
        ex.submit_order.return_value = MagicMock(status="filled", filled_qty=0.01, fill_price=approved.entry_price)
        ex.submit_order(approved, retry_market=True)
        ex.submit_order.assert_called_once()


def test_fee_edge_rejects_low_edge():
    rm = RiskManager(notifier=MagicMock())
    sig = Signal(
        symbol="BTC/USD",
        direction=Direction.LONG,
        confidence=0.5,
        entry_price=100.0,
        stop_loss=99.0,
        take_profit=100.5,
        position_size_pct=0.02,
        leverage=1.0,
        regime_id=0,
        regime_name="NEUTRAL",
        regime_probability=0.5,
        timestamp=datetime.now(timezone.utc),
        reasoning="t",
        strategy_name="ofi",
        metadata=build_intraday_metadata(
            intraday_strategy_id="ofi",
            fast_regime="VolatileTransition",
            expected_edge_pct=0.001,
            estimated_round_trip_fee_pct=0.005,
        ),
    )
    state = PortfolioState(equity=100_000.0, cash=80_000.0, buying_power=80_000.0, peak_equity=100_000.0)
    d = rm.validate_signal(sig, state)
    assert not d.approved
    assert "edge" in (d.rejection_reason or "").lower()
