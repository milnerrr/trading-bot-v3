# Legacy pre–market-regime stack

This directory is **frozen reference code** from the previous design: signal confluence, sentiment (FinBERT/Claude), candidate ranking, rotation, and the old backtester/diagnostics.

The live bot in the repo root no longer imports these modules. Use this tree only for comparison or one-off analysis.

**Contents**

- `signal_engine.py`, `sentiment.py`, `candidate_ranking.py` — live signal and ranking pipeline
- `backtester.py`, `backtest_diagnostics.py` — historical simulation
- `download_historical_bars.py` — CLI helper for bar CSV export
- `tests/` — unit tests that targeted the above
