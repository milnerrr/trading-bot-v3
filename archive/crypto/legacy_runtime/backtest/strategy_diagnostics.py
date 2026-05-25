"""Helpers for per-strategy filter attribution diagnostics."""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Dict, Iterable, List, Mapping

import pandas as pd


class StrategyDiagnostics:
    """Collect and export per-strategy filter counters."""

    def __init__(self) -> None:
        self._counters: Dict[str, Dict[str, int]] = defaultdict(dict)

    def inc(self, strategy_id: str, counter_name: str, amount: int = 1) -> None:
        sid = str(strategy_id)
        key = str(counter_name)
        cur = int(self._counters[sid].get(key, 0))
        self._counters[sid][key] = cur + int(amount)

    def snapshot(self) -> Dict[str, Dict[str, int]]:
        return {
            sid: {name: int(value) for name, value in counters.items()}
            for sid, counters in self._counters.items()
        }


def _sorted_counter_items(counters: Mapping[str, int]) -> Iterable[tuple[str, int]]:
    # Preserve insertion order for readability in exported CSV.
    return counters.items()


def to_attribution_rows(
    diagnostics: Mapping[str, Mapping[str, int]],
) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for strategy_id, counters in diagnostics.items():
        bars_checked = max(int(counters.get("bars_checked", 0)), 0)
        prior = None
        for counter_name, count in _sorted_counter_items(counters):
            c = max(int(count), 0)
            prior_count = int(prior) if prior is not None else bars_checked
            pass_rate_from_prior = (float(c) / float(prior_count)) if prior_count > 0 else 0.0
            pass_rate_from_bars = (float(c) / float(bars_checked)) if bars_checked > 0 else 0.0
            rows.append(
                {
                    "strategy_id": str(strategy_id),
                    "filter_name": str(counter_name),
                    "count": c,
                    "prior_count": prior_count,
                    "pass_rate_from_prior": pass_rate_from_prior,
                    "pass_rate_from_bars": pass_rate_from_bars,
                }
            )
            prior = c
    return rows


def write_strategy_filter_attribution_csv(
    output_dir: str,
    diagnostics: Mapping[str, Mapping[str, int]],
) -> None:
    rows = to_attribution_rows(diagnostics)
    df = pd.DataFrame(
        rows,
        columns=[
            "strategy_id",
            "filter_name",
            "count",
            "prior_count",
            "pass_rate_from_prior",
            "pass_rate_from_bars",
        ],
    )
    df.to_csv(f"{output_dir}/strategy_filter_attribution.csv", index=False)
