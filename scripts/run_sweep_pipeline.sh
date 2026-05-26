#!/usr/bin/env bash
# Run stages 2–4 of BACKTEST_SWEEP_BRIEF.md (after coarse sweep completes).
set -euo pipefail
cd "$(dirname "$0")/.."
source venv/bin/activate
export PYTHONPATH=.

COARSE_DIR="${1:-$(ls -td output/backtests/spy_coarse_sweep_* 2>/dev/null | head -1)}"
if [[ -z "$COARSE_DIR" || ! -d "$COARSE_DIR" ]]; then
  echo "Coarse run directory not found. Pass path or wait for coarse sweep to finish." >&2
  exit 1
fi

echo "=== Analyse coarse: $COARSE_DIR ==="
python scripts/analyse_sweep.py \
  --run-dir "$COARSE_DIR" \
  --top-n 20 \
  --min-trades 15 \
  --export-top-configs output/backtests/coarse_top_configs.json

echo "=== Build fine sweep config ==="
python scripts/build_fine_sweep_config.py --coarse-run-dir "$COARSE_DIR"

echo "=== Fine sweep ==="
python scripts/run_walk_forward_backtest.py \
  --backtest-config docs/backtesting/configs/fine_sweep_config.json \
  --run-name spy_fine_sweep

FINE_DIR="$(ls -td output/backtests/spy_fine_sweep_* | head -1)"
echo "=== Analyse fine: $FINE_DIR ==="
python scripts/analyse_sweep.py \
  --run-dir "$FINE_DIR" \
  --top-n 5 \
  --min-trades 20 \
  --export-top-configs output/validation/top5_configs.json

echo "=== Validation batch (5 configs × 4 windows) ==="
python scripts/run_validation_batch.py \
  --configs output/validation/top5_configs.json \
  --limit-configs 5

echo "=== Final report ==="
python scripts/build_validation_report.py

echo "Done. See output/validation/FINAL_REPORT.md"
