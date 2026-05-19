from __future__ import annotations

from backtest.intraday_discrete_runner import _aggregate_risk_rejected


def test_aggregate_risk_rejected_counts_known_and_unknown_codes():
    rows = [
        {"reason": "risk_manager", "risk_reject_code": "fee_edge"},
        {"reason": "risk_manager", "risk_reject_code": "fee_edge"},
        {"reason": "risk_manager", "risk_reject_code": "made_up_code"},
        {"reason": "invalid_signal", "risk_reject_code": "fee_edge"},
        {"reason": "risk_manager", "risk_reject_code": None},
    ]
    counts = _aggregate_risk_rejected(rows)
    assert counts["fee_edge"] == 2
    assert counts["unknown_risk_rejection"] == 1
    assert counts["made_up_code"] == 1
    assert counts["confidence_too_low"] == 0
