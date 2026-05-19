"""Helpers for writing structured risk rejection diagnostics."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any, Dict, Iterable, List

RISK_REJECTION_LOG_COLUMNS: List[str] = [
    "timestamp",
    "symbol",
    "strategy_id",
    "fast_regime",
    "hmm_state",
    "rejection_code",
    "rejection_reason",
    "entry_price",
    "stop_loss",
    "take_profit",
    "position_size_pct",
    "confidence",
    "expected_edge_pct",
    "estimated_round_trip_fee_pct",
    "fee_edge_threshold_pct",
    "take_profit_edge_pct",
    "portfolio_equity",
    "available_cash",
    "open_positions",
    "proposed_notional",
    "raw_qty",
    "rounded_qty",
    "min_qty",
    "crypto_min_notional_usd",
    "min_trade_increment",
]


def write_risk_rejection_log_csv(output_dir: Path, rows: Iterable[Dict[str, Any]]) -> Path:
    """Write `risk_rejection_log.csv` with stable headers for downstream tools."""
    path = output_dir / "risk_rejection_log.csv"
    normalized_rows = list(rows)
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=RISK_REJECTION_LOG_COLUMNS, extrasaction="ignore")
        writer.writeheader()
        for row in normalized_rows:
            writer.writerow({key: row.get(key) for key in RISK_REJECTION_LOG_COLUMNS})
    return path
