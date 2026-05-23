#!/usr/bin/env python3
"""Run BTC/USD reclaim event study (research only — no strategy changes)."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from research.reclaim_study import run_reclaim_study  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logger = logging.getLogger(__name__)


def main() -> int:
    parser = argparse.ArgumentParser(description="BTC/USD reclaim event study")
    parser.add_argument(
        "--bars-path",
        default=None,
        help="Optional parquet/csv of 5m OHLCV (default: fetch/cache under data/research/cache/)",
    )
    parser.add_argument(
        "--refresh-cache",
        action="store_true",
        help="Re-download bars and recompute FastRegime cache",
    )
    parser.add_argument(
        "--output-dir",
        default=str(REPO_ROOT / "data" / "research"),
        help="Directory for CSV/JSON/MD outputs",
    )
    args = parser.parse_args()

    study, summary = run_reclaim_study(
        bars_path=args.bars_path,
        refresh_cache=args.refresh_cache,
        output_dir=Path(args.output_dir),
    )
    logger.info("Wrote %d events, %d summary rows", len(study), len(summary))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
