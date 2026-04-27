#!/usr/bin/env bash
# Backtest config.WATCHLIST in one process with shared daily trade-cap enforcement.
# Usage: ./run_backtest_watchlist.sh [days] [sentiment]
#   Defaults: days=30, sentiment=0.6
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p backtest_logs

DAYS="${1:-30}"
SENTIMENT="${2:-0.6}"
LOG="backtest_logs/backtest_$(date +%Y%m%d_%H%M%S).log"

echo "========== WATCHLIST $(date -u) =========="
PYTHONUNBUFFERED=1 python3 backtester.py \
  --watchlist \
  --portfolio-limit \
  --days "$DAYS" \
  --sentiment "$SENTIMENT" 2>&1 | tee "$LOG"
echo "Wrote $LOG"
