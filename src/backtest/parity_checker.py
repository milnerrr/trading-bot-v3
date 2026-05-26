"""Parity checker utilities for event-level comparison."""

from __future__ import annotations

from typing import Any


class ParityChecker:
    """Compares event streams from backtest replay and reference modules."""

    def __init__(self, tolerance: float = 1e-8) -> None:
        self.tolerance = tolerance

    def compare_event_logs(self, expected: list[dict[str, Any]], actual: list[dict[str, Any]]) -> dict[str, Any]:
        mismatches: list[dict[str, Any]] = []
        matched = 0
        for idx, expected_event in enumerate(expected):
            if idx >= len(actual):
                mismatches.append({"index": idx, "reason": "missing_actual", "expected": expected_event})
                continue
            actual_event = actual[idx]
            if self._events_match(expected_event, actual_event):
                matched += 1
            else:
                mismatches.append({"index": idx, "expected": expected_event, "actual": actual_event})
        if len(actual) > len(expected):
            for idx in range(len(expected), len(actual)):
                mismatches.append({"index": idx, "reason": "unexpected_actual", "actual": actual[idx]})
        return {
            "matched_events": matched,
            "mismatched_events": len(mismatches),
            "missing_events": max(len(expected) - len(actual), 0),
            "status": "PASS" if not mismatches else "FAIL",
            "mismatches": mismatches,
        }

    def _events_match(self, expected: dict[str, Any], actual: dict[str, Any]) -> bool:
        if set(expected.keys()) != set(actual.keys()):
            return False
        for key, expected_value in expected.items():
            actual_value = actual[key]
            if isinstance(expected_value, float) or isinstance(actual_value, float):
                if abs(float(expected_value) - float(actual_value)) > self.tolerance:
                    return False
            else:
                if expected_value != actual_value:
                    return False
        return True
