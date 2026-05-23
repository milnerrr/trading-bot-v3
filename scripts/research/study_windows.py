"""Research calendar windows for BTC/USD event studies."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

# (id, kind, start inclusive, end inclusive)
WINDOW_DEFS: List[Tuple[str, str, str, str]] = [
    ("dev_2024_q1", "development", "2024-01-01", "2024-03-31"),
    ("val_2024_q2", "validation", "2024-04-01", "2024-06-30"),
    ("dev_2024_q3", "development", "2024-07-01", "2024-09-30"),
    ("val_2024_q4", "validation", "2024-10-01", "2024-12-31"),
    ("dev_2025_q1", "development", "2025-01-01", "2025-03-31"),
    ("val_2025_q2", "validation", "2025-04-01", "2025-06-30"),
    ("val_2025_q4", "validation", "2025-10-01", "2025-12-31"),
    ("dev_2026_recent", "development", "2026-02-18", "2026-05-18"),
]

FULL_RANGE_START = "2024-01-01"
FULL_RANGE_END = "2026-05-18"


@dataclass(frozen=True)
class FeeScenario:
    taker_fee: float
    round_trip: float
    edge_gate_1_5x: float

    @property
    def label(self) -> str:
        return f"rt_{self.round_trip:.4f}"


FEE_SCENARIOS: List[FeeScenario] = [
    FeeScenario(0.0025, 0.0050, 0.0075),
    FeeScenario(0.0020, 0.0040, 0.0060),
    FeeScenario(0.0015, 0.0030, 0.0045),
    FeeScenario(0.0010, 0.0020, 0.0030),
]

HIT_RATE_THRESHOLDS_PCT = (0.30, 0.45, 0.60, 0.75)
