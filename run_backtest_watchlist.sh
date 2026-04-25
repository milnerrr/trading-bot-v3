#!/usr/bin/env bash
# Backtest all symbols in config.WATCHLIST; log to backtest_logs/ with a timestamped filename.
# Usage: ./run_backtest_watchlist.sh [days] [sentiment]
#   Defaults: days=30, sentiment=0.6
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p backtest_logs

DAYS="${1:-30}"
SENTIMENT="${2:-0.6}"
LOG="backtest_logs/backtest_$(date +%Y%m%d_%H%M%S).log"

for s in $(python -c "import config; print(' '.join(config.WATCHLIST))"); do
  echo "========== $s $(date -u) =========="
  PYTHONUNBUFFERED=1 python backtester.py --symbol "$s" --days "$DAYS" --sentiment "$SENTIMENT"
done 2>&1 | tee "$LOG"
echo "Wrote $LOG"
