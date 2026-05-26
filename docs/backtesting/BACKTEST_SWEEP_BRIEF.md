# Backtest Sweep Brief — Find a SPY Configuration That Beats Buy-and-Hold

## Goal

Run a staged parameter sweep against the existing SPY noise-boundary intraday momentum backtester. Find a parameter configuration whose out-of-sample performance beats SPY buy-and-hold over multiple 6-month windows on **both** total return and risk-adjusted metrics.

Acceptance gate (per window):

1. OOS total return > SPY buy-and-hold total return for the same window
2. OOS Sharpe > SPY buy-and-hold Sharpe for the same window
3. OOS max drawdown < SPY buy-and-hold max drawdown (less negative) for the same window
4. OOS trade count ≥ 20 (statistical floor)

A winning configuration is one that passes the gate on **at least 3 of the 4 benchmark windows** in `configs/benchmark_windows.json` (see Section 5).

## Scope

You are the sole agent running this plan end-to-end. The backtester already exists and is audited green at `src/backtest/`. You are not refactoring code. You are running it, sweeping configs, analysing results, and reporting.

Repository: `/Users/milnerr/Projects/trading-bot-v3`. Pytest needs `PYTHONPATH=.` until that fix lands; use it.

## What the backtester gives you for free

- `python scripts/run_walk_forward_backtest.py --config <PATH>` runs a walk-forward optimisation with a config-defined parameter grid.
- The walk-forward engine handles train/test split, purge, parameter selection per fold, and OOS aggregation.
- Output lands in `output/backtests/{run_id}/` with `trades.csv`, `fold_metrics.csv`, `aggregate_metrics.json`, etc.
- Dotted-path parameter overrides work for any key in `strategy_config.json`. You can sweep anything in `noise_boundary.*`, `vwap_exit.*`, `position_sizing.*`, `risk_manager.*`, `execution.*`.

What's missing and you need to add (small, contained):

1. **SPY buy-and-hold benchmark calculator** — see Section 7. Single script, ~80 lines.
2. **Sweep harness** — a thin wrapper that runs multiple `backtest_config.json` variants back-to-back and aggregates results across windows. See Section 6.

## Plan: 4 stages

```
Stage 1: Setup + benchmark    (~1 hour)
Stage 2: Coarse sweep          (~3-6 hours wall time)
Stage 3: Fine sweep            (~2-4 hours wall time)
Stage 4: Multi-window validation + report
```

---

## Stage 1 — Setup and benchmark

### 1.1 Confirm data coverage

```bash
cd /Users/milnerr/Projects/trading-bot-v3
source venv/bin/activate

# Check raw data window
python -c "
import pandas as pd
df = pd.read_parquet('data/raw/spy_1min.parquet')
print('SPY 1min:', df.index.min(), '->', df.index.max(), 'bars:', len(df))
df = pd.read_parquet('data/raw/spy_daily.parquet')
print('SPY daily:', df.index.min(), '->', df.index.max(), 'days:', len(df))
df = pd.read_parquet('data/raw/vix_daily.parquet')
print('VIX daily:', df.index.min(), '->', df.index.max(), 'days:', len(df))
"
```

Must cover at least 2020-01-01 through 2026-05-01. If it doesn't, run `python scripts/download_backtest_data.py` first.

### 1.2 Build the SPY buy-and-hold benchmark

Create `scripts/benchmark_buy_and_hold.py` (spec in Section 7). It must:

- Load `data/raw/spy_daily.parquet`
- For each window in `configs/benchmark_windows.json`, compute total return %, Sharpe, max drawdown %, profit factor (n/a for buy-and-hold; report `null`), and daily volatility
- Write results to `output/benchmarks/buy_and_hold_by_window.json`

Run it once. Numbers are now your bar to clear.

### 1.3 Sanity baseline

Run the bot with default config on one benchmark window to confirm the pipeline works end-to-end:

```bash
python scripts/run_walk_forward_backtest.py \
    --config config/backtest_config.json \
    --run-id baseline_sanity
```

Check the resulting `output/backtests/baseline_sanity/aggregate_metrics.json`. If `total_trades == 0` or the run errors, stop and diagnose before sweeping.

---

## Stage 2 — Coarse sweep

Goal: scan a wide net cheaply. Identify which lever families move the needle.

### 2.1 Config

Use `configs/coarse_sweep_config.json` (provided in this folder). It is a copy of `config/backtest_config.json` with an expanded `parameter_grid` block covering 6 levers × 3-4 values each. ~600 combinations.

Levers covered:

| Lever | Values | Why |
|---|---|---|
| `noise_boundary.lookback_days` | 7, 14, 21, 30 | Faster vs slower regime adaptation |
| `noise_boundary.gap_adjustment_enabled` | true, false | Does gap logic help or hurt? |
| `position_sizing.target_daily_vol_pct` | 0.5, 1.0, 2.0, 3.0 | Sizing aggressiveness |
| `position_sizing.max_leverage` | 1.0, 2.0, 4.0 | Cap intraday leverage |
| `risk_manager.max_daily_loss_pct` | 1.0, 2.0, 4.0 | When to halt |
| `risk_manager.hard_stop_pct` | 0.5, 1.0, 1.5, 2.0 | Per-trade stop loss |

Cartesian = 4 × 2 × 4 × 3 × 3 × 4 = **1152 combos**. The walk-forward engine evaluates each combo on train windows only, so this fits in 3-6 hours on the Mac Studio. If runtime is bad, drop `gap_adjustment_enabled` from this stage.

### 2.2 Run

```bash
python scripts/run_walk_forward_backtest.py \
    --config docs/backtesting/configs/coarse_sweep_config.json \
    --run-id coarse_sweep_$(date +%Y%m%d)
```

### 2.3 Analyse

Use `docs/backtesting/configs/analyse_sweep.py` (you'll write this — spec below) to:

1. Load `output/backtests/coarse_sweep_*/parameter_surface.csv`
2. For each lever, compute the marginal effect on OOS Sharpe (average Sharpe per lever value, holding others variable)
3. Rank top 20 combos by OOS Sharpe with `total_trades >= 20` floor
4. Output `output/backtests/coarse_sweep_*/analysis.md`

Decide the top 2-3 best-performing regions of the grid. Those become the seed for Stage 3.

---

## Stage 3 — Fine sweep

Goal: zoom in on the promising regions. Tighter spacing, smaller grid, possibly new levers.

### 3.1 Config

Copy `configs/fine_sweep_config.template.json`. Replace the `parameter_grid` block with:

- Top 2-3 best regions from Stage 2, with tighter spacing (e.g. if `lookback_days=14` won coarsely, sweep `12, 14, 16, 18`)
- Add second-tier levers not covered in Stage 2:
  - `risk_manager.vix_elevated_threshold` (30, 40, 50)
  - `risk_manager.vix_elevated_size_multiplier` (0.5, 1.0, 1.5) — note: < 1.0 means de-risk in high VIX
  - `risk_manager.max_vix_regime_entry` (40, 60, 80, null)
  - `vwap_exit.vwap_as_trailing_floor_for_longs` (true, false)
  - `vwap_exit.vwap_as_trailing_ceiling_for_shorts` (true, false)

Target ~300-600 combinations total. The narrower you can be, the better the signal.

### 3.2 Run and analyse

Same drill as Stage 2.

```bash
python scripts/run_walk_forward_backtest.py \
    --config docs/backtesting/configs/fine_sweep_config.json \
    --run-id fine_sweep_$(date +%Y%m%d)
```

Select **top 5 configurations** by OOS Sharpe with `total_trades >= 20` and `max_drawdown_pct > -10`.

---

## Stage 4 — Multi-window validation

This is the real test. Stage 2 and 3 picked configs that look good across the full available history. Now you check whether those configs survive across multiple distinct 6-month windows.

### 4.1 The windows

`configs/benchmark_windows.json` defines four 6-month windows chosen for regime diversity:

| Window | Period | Regime |
|---|---|---|
| W1 | 2022-07-01 → 2022-12-31 | Bear / rising VIX |
| W2 | 2023-04-01 → 2023-09-30 | Slow grind up |
| W3 | 2024-01-01 → 2024-06-30 | Bull, low VIX |
| W4 | 2025-09-01 → 2026-02-28 | Recent / unseen |

For each top-5 config from Stage 3, run a fixed-config backtest (no walk-forward; the params are frozen) over each window.

### 4.2 Fixed-config runner

Use `scripts/run_fixed_config_backtest.py` (you'll write this — spec in Section 7). For each (config, window) pair, it:

1. Applies the fixed parameter set to `strategy_config.json` (in-memory, no file mutation)
2. Runs event replay over `[window.start, window.end]` directly (no train/test split)
3. Writes `output/validation/{config_id}/{window_id}/` with `trades.csv`, `daily_equity.csv`, and `metrics.json`

### 4.3 Compare against buy-and-hold

For each (config, window), produce a comparison row:

| config_id | window_id | strat_return_pct | bh_return_pct | strat_sharpe | bh_sharpe | strat_max_dd_pct | bh_max_dd_pct | strat_trades | passes_gate |
|---|---|---|---|---|---|---|---|---|---|

`passes_gate = True` iff all four acceptance criteria pass for that window.

Final ranking: a config wins if it passes the gate on ≥ 3 of 4 windows. Tiebreaker: highest mean OOS Sharpe across windows.

### 4.4 Report

Produce `output/validation/FINAL_REPORT.md` containing:

1. Executive summary: did anything beat buy-and-hold? Name the winner if any.
2. Full comparison table (top 5 configs × 4 windows = 20 rows).
3. The winning config's full parameter set, ready to drop into `config/strategy_config.json`.
4. Equity curves: PNG plots of strategy vs buy-and-hold for each of the 4 windows for the winning config (use matplotlib, save to `output/validation/{winner}/`).
5. Honest failure modes: which windows did the winner struggle on, and why.

---

## 5. Benchmark windows file

`configs/benchmark_windows.json` is provided. Do not change it without flagging — that's the spec.

## 6. Sweep harness

The walk-forward CLI already supports `--config` and `--run-id`. The "sweep harness" is just a bash loop or a Python wrapper if you want richer logging. Recommended Python wrapper at `scripts/run_sweep.py`:

```python
# Pseudocode — implement as needed
import json, subprocess, sys
from pathlib import Path

def main(sweep_config_path: Path, run_id_prefix: str) -> None:
    cfg = json.loads(sweep_config_path.read_text())
    # The wrapper just invokes the existing CLI; the engine handles the grid expansion.
    subprocess.run([
        sys.executable, "scripts/run_walk_forward_backtest.py",
        "--config", str(sweep_config_path),
        "--run-id", run_id_prefix,
    ], check=True)
```

The walk-forward engine itself handles the grid expansion (`parameter_grid.py` already does cartesian product). You do not need a separate harness for the grid.

## 7. Scripts to write

### 7.1 `scripts/benchmark_buy_and_hold.py`

```
Inputs:
  --daily-bars     default: data/raw/spy_daily.parquet
  --windows        default: docs/backtesting/configs/benchmark_windows.json
  --output         default: output/benchmarks/buy_and_hold_by_window.json

Per window:
  - Slice daily bars to [start, end]
  - Compute total_return_pct = 100 * (close[-1] / close[0] - 1)
  - daily_returns = close.pct_change().dropna()
  - sharpe = sqrt(252) * daily_returns.mean() / daily_returns.std(ddof=1)
  - equity_curve = (1 + daily_returns).cumprod()
  - max_drawdown_pct = 100 * (equity_curve / equity_curve.cummax() - 1).min()
  - daily_vol_pct = 100 * daily_returns.std(ddof=1)

Output JSON shape:
{
  "windows": {
    "W1_2022H2_bear": {
      "start": "2022-07-01",
      "end": "2022-12-31",
      "total_return_pct": -7.41,
      "sharpe": -0.42,
      "max_drawdown_pct": -17.21,
      "daily_vol_pct": 1.65,
      "trading_days": 127
    },
    ...
  }
}
```

### 7.2 `scripts/run_fixed_config_backtest.py`

```
Inputs:
  --strategy-config  default: config/strategy_config.json
  --param-overrides  JSON string of dotted-path overrides, e.g.
                     '{"noise_boundary.lookback_days": 14, "risk_manager.hard_stop_pct": 1.0}'
  --start            YYYY-MM-DD
  --end              YYYY-MM-DD
  --output-dir       e.g. output/validation/cfg_001/W1_2022H2_bear/

Behaviour:
  - Load strategy config
  - Apply overrides via parameter_grid.merge_with_base_config
  - Construct data provider, event replay, executor with the merged config
  - Run replay over [start, end] without any train/test split
  - Write trades.csv, daily_equity.csv, metrics.json to output dir

This reuses src/backtest/event_replay.py and src/backtest/metrics.py directly.
```

### 7.3 `scripts/analyse_sweep.py`

```
Inputs:
  --run-dir       e.g. output/backtests/coarse_sweep_20260527/
  --top-n         default: 20
  --min-trades    default: 20

Behaviour:
  - Load parameter_surface.csv and aggregate_metrics.json
  - For each parameter, compute the marginal effect on OOS Sharpe:
      group by that param's value, average Sharpe across all combos
  - Rank top N combos by OOS Sharpe with total_trades >= min_trades floor
  - Identify the 2-3 best "regions" (parameter value clusters where Sharpe > median)
  - Write run_dir/analysis.md
```

### 7.4 `scripts/build_validation_report.py`

```
Inputs:
  --validation-dir  output/validation/
  --benchmark-file  output/benchmarks/buy_and_hold_by_window.json
  --output          output/validation/FINAL_REPORT.md

Behaviour:
  - For each config_id × window_id pair, load metrics.json
  - Load buy-and-hold benchmark
  - Compute the per-window gate (4 criteria from Section 1)
  - Build the comparison table
  - For the top-ranked config, generate matplotlib PNGs of equity curves vs buy-and-hold
  - Write FINAL_REPORT.md
```

## 8. Constraints

- **No code changes inside `src/backtest/`.** The backtester is frozen. If something there blocks you, document it, do NOT modify it.
- **No Alpaca calls during sweeps.** Use cached parquet only. If `download_backtest_data.py` needs to run to extend coverage, do that once at Stage 1 and only once.
- **Cap concurrency.** The walk-forward engine is single-threaded by design (parity contract). Do not parallelise individual backtests across processes — you'll break determinism. If you need to parallelise, parallelise across coarse-sweep config files, not within one.
- **Determinism.** Same config, same data, same result. If you can't reproduce a winning config's numbers byte-for-byte on a re-run, treat it as a failure and investigate.
- **Honesty in reporting.** If nothing beats buy-and-hold, the report says so. Do not cherry-pick windows or stretch the gate definition to manufacture a win.

## 9. Deliverables checklist

- [ ] `output/benchmarks/buy_and_hold_by_window.json` exists with all 4 windows
- [ ] Coarse sweep complete, `analysis.md` written, top regions identified
- [ ] Fine sweep complete, top 5 configs identified
- [ ] Validation runs complete: 5 configs × 4 windows = 20 backtests
- [ ] `output/validation/FINAL_REPORT.md` written
- [ ] If a winner exists: its config JSON snippet is in the report, ready to paste into `config/strategy_config.json`
- [ ] If no winner exists: the report says so, with specific evidence (which gates failed, on which windows, by how much)

## 10. Done when

You hand back the FINAL_REPORT and either:

(a) A winning config, with the four acceptance criteria met on ≥ 3 of 4 windows, and ready-to-deploy parameter values. OR

(b) A clear "no config in this sweep beats buy-and-hold" result, with the specific gates that failed and a short recommendation for the next sweep (which levers to expand, which to drop, which timeframes to revisit).
