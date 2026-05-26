# Backtest Performance Fixes

Apply these in order. Stop when wall time is acceptable.

## Tier 1 — Config only (no code changes)

Already applied in `configs/coarse_sweep_config.json`:

- Grid cut from 1152 → 192 combos (drop `gap_adjustment_enabled` and `max_leverage` from coarse)
- Train window 24 → 12 months
- Step 3 → 6 months
- `target_daily_vol_pct` from 4 values to 2

Expected: coarse sweep drops from ~16 hours to **~20-40 minutes** on Mac Studio.

If that's good enough, stop here.

## Tier 2 — Inner loop speedups (one-time code change)

File: `src/backtest/event_replay.py`

### Fix 1: Replace per-bar Bar object construction with a namedtuple

Currently lines 60-69 of `event_replay.py` build a new anonymous class per minute bar. That's ~226M heap allocations per fold at full grid.

Replace:

```python
bar_obj = type("Bar", (), {"high": float(bar["high"]), ...})()
```

With (at module scope):

```python
from collections import namedtuple
Bar = namedtuple("Bar", ["high", "low", "close", "volume"])
```

And in the loop:

```python
bar_obj = Bar(
    high=float(bar["high"]),
    low=float(bar["low"]),
    close=float(bar["close"]),
    volume=float(bar.get("volume", 0.0)),
)
```

Expected: 1.5-2x speedup on inner loop.

### Fix 2: Switch from `.iterrows()` to numpy column access

Replace the `for idx, bar in bars.iterrows()` pattern with:

```python
ts_arr = bars["timestamp_et"].values            # numpy datetime64[ns]
high_arr = bars["high"].to_numpy()
low_arr = bars["low"].to_numpy()
close_arr = bars["close"].to_numpy()
volume_arr = bars["volume"].to_numpy() if "volume" in bars else np.zeros(len(bars))
n = len(bars)
for i in range(n):
    ts = pd.Timestamp(ts_arr[i]).to_pydatetime()
    bar_obj = Bar(high_arr[i], low_arr[i], close_arr[i], volume_arr[i])
    next_bar_close = close_arr[i + 1] if i + 1 < n else None
    ...
```

This removes pandas per-row overhead entirely.

Expected: 2-3x speedup on inner loop.

### Fix 3: Gate entry checks on minute boundaries

Currently `signal_engine.evaluate_entry_signal(...)` is called every minute. Entry can only fire at `:00` and `:30`.

In the loop:

```python
minute = ts.minute
if minute == 0 or minute == 30:
    signal = self.signal_engine.evaluate_entry_signal(...)
    if signal != "NONE":
        ...
```

Skips 28 out of every 30 entry evaluations. Modest win, easy fix.

Expected: 5-10% speedup.

## Tier 3 — Cross-combo caching (one-time code change)

File: `src/backtest/walk_forward.py`

The grid optimiser re-runs the full session replay for every combo. Several inputs are combo-invariant per session:

- `daily_bars` (depends only on session date and largest lookback)
- `today_open`
- `vix`
- `bars` itself (the minute bar slice)

Cache these once per session, reuse across all combos in the same fold.

Sketch: inside `optimise_on_train`, pre-build a `SessionContext` per session date in the fold's train window:

```python
session_contexts = {}
max_lookback = max(c.get("noise_boundary", {}).get("lookback_days", 14) for c in combos) + 5
for session_date in sessions_in_window:
    session_contexts[session_date] = SessionContext(
        bars=self.data_provider.get_session_bars(session_date),
        daily_bars=self.data_provider.get_daily_bars_before(session_date, max_lookback),
        today_open=self.data_provider.get_today_open(session_date),
        vix=self.data_provider.get_vix_for_date(session_date) if has_vix else 0.0,
    )
```

Then have `event_replay.run_session` accept a `SessionContext` instead of looking these up itself. Each combo replays against the cached context with its own params.

Expected: 5-20x speedup depending on data provider cache hit rate (it appears to cache on `_minute_df`, but the per-call slicing still costs).

## Tier 4 — Parallelise grid combos (one-time code change)

Once Tier 3 lands, parallelise across combos within a fold.

```python
from concurrent.futures import ProcessPoolExecutor
import os

n_workers = max(1, os.cpu_count() - 2)  # leave 2 cores for OS/IDE
with ProcessPoolExecutor(max_workers=n_workers) as ex:
    futures = [ex.submit(_run_combo, params, session_contexts, ...) for params in combos]
    results = [f.result() for f in futures]
```

`_run_combo` must be a top-level (picklable) function. It receives the immutable session contexts via shared file paths or `multiprocessing.shared_memory` to avoid re-pickling 504 sessions × N bars per worker.

Expected: 6-10x speedup on Mac Studio (M3 Pro has 11 perf cores).

**Important:** parallelism is fine for parameter optimisation. Do NOT parallelise the parity-replay path — that one must stay single-threaded.

## Recommended order

1. Apply Tier 1 (already done). Run a smoke test with `--max-folds 1` to confirm fold completes in < 5 minutes.
2. If still too slow, do Tier 2. Easy ~3x.
3. If still too slow, do Tier 3. Harder but big win.
4. Tier 4 only if you're sweeping many configs over many windows. For a single coarse + fine + 20 validations, Tier 1+2 should be enough.

## Smoke test commands

```bash
cd /Users/milnerr/Projects/trading-bot-v3
source venv/bin/activate

# Sanity: 1 fold, 1 combo
python scripts/run_walk_forward_backtest.py \
    --config docs/backtesting/configs/coarse_sweep_config.json \
    --max-folds 1 \
    --run-id smoke

# Time it
time python scripts/run_walk_forward_backtest.py \
    --config docs/backtesting/configs/coarse_sweep_config.json \
    --max-folds 1 \
    --run-id smoke_timed
```

If `--max-folds` isn't supported by the runner yet, edit the config to set `end_date` such that only one fold is built (e.g. `start_date: 2022-01-01`, `end_date: 2023-06-01` with `train_months: 12, test_months: 3, step_months: 6`).
