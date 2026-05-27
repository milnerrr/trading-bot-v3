"""Tests for parity event-log comparisons."""

from __future__ import annotations

from src.backtest.parity_checker import ParityChecker


def test_identical_logs_pass():
    checker = ParityChecker()
    events = [{"event": "entry", "price": 100.0}, {"event": "exit", "price": 101.0}]
    report = checker.compare_event_logs(events, list(events))
    assert report["status"] == "PASS"
    assert report["mismatched_events"] == 0


def test_different_signal_timestamp_fails():
    checker = ParityChecker()
    expected = [{"event": "entry", "timestamp": "2026-01-01T10:00:00"}]
    actual = [{"event": "entry", "timestamp": "2026-01-01T10:30:00"}]
    report = checker.compare_event_logs(expected, actual)
    assert report["status"] == "FAIL"
    assert report["mismatched_events"] == 1


def test_float_tolerance_respected():
    checker = ParityChecker(tolerance=1e-5)
    expected = [{"event": "vwap", "value": 100.0}]
    actual = [{"event": "vwap", "value": 100.000001}]
    report = checker.compare_event_logs(expected, actual)
    assert report["status"] == "PASS"


def test_parity_live_vs_backtest_hard_stop():
    checker = ParityChecker(tolerance=1e-6)
    expected = [
        {"event": "entry", "symbol": "SPY", "price": 100.0, "side": "long"},
        {"event": "exit", "symbol": "SPY", "price": 99.0, "reason": "hard_stop", "pnl_usd": -1.0},
    ]
    actual = [
        {"event": "entry", "symbol": "SPY", "price": 100.0, "side": "long"},
        {"event": "exit", "symbol": "SPY", "price": 99.0, "reason": "hard_stop", "pnl_usd": -1.0},
    ]
    report = checker.compare_event_logs(expected, actual)
    assert report["status"] == "PASS"
