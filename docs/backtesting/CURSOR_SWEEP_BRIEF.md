# Cursor Sweep Brief — SPY Strategy Parameter Search

## 1. Mission

Find a SPY parameter configuration whose out-of-sample (OOS) performance beats SPY buy-and-hold across multiple 6-month windows on both total return and risk-adjusted metrics (Sharpe and max drawdown). The work runs end-to-end in this repo using the existing walk-forward backtester, the cached parquet data, and the four pre-defined benchmark windows. If no configuration clears the gate, the final report says so plainly with evidence.

## 2. Acceptance gate

A candidate config passes a single window when **all four** criteria hold on that window:

1. OOS total return % > SPY buy-and-hold total return % for the same window.
2. OOS Sharpe > SPY buy-and-hold Sharpe for the same window.
3. OOS max drawdown % is less negative (i.e. shallower) than SPY buy-and-hold for the same window.
4. OOS trade count >= 20.

A **winning** config passes the gate on **>=3 of 4** windows (W1–W4 in `docs/backtesting/configs/benchmark_windows.json`). Tiebreaker: highest mean OOS Sharpe across all four windows.

If no config achieves >=3 wins, report the best-performing config honestly and state that buy-and-hold was not beaten.

## 3. Repo state

- **Tests green.** 78 pytest tests pass. Run them with `PYTHONPATH=. pytest tests/ -v` (pytest.ini path issue is a known wart; the env var workaround is the supported entry point).
- **Performance fixes applied.** `src/backtest/event_replay.py` and `src/backtest/backtest_data_provider.py` now use a per-session bar cache, sorted date arrays with `bisect`, numpy column extraction, a `namedtuple` Bar, and minute-gated entry checks. Smoke run timing: 1 fold × 2 combos = ~18 seconds. The full 192-combo coarse sweep is expected to land at ~30–50 minutes wall time on a typical Mac.
- **CLI shape (real flags, no `--config` or `--run-id`).** The walk-forward runner is `scripts/run_walk_forward_backtest.py`. Real flags: `--backtest-config`, `--strategy-config`, `--start`, `--end`, `--run-name`, `--download-data`, `--force-redownload`, `--fold-limit`, `--params-limit`, `--slippage-bps`, `--no-shorts`, `--parity-mode`, `--debug-trace`. Outputs go to `output/backtests/{run_name}_{timestamp}/`.
- **Data on disk.** `data/raw/spy_1min.parquet`, `data/raw/spy_daily.parquet`, `data/raw/vix_daily.parquet`, all covering roughly 2019-01 through 2026.
- **Coarse sweep config.** `docs/backtesting/configs/coarse_sweep_config.json` is trimmed to 192 combinations across four levers: `noise_boundary.lookback_days`, `position_sizing.target_daily_vol_pct`, `risk_manager.max_daily_loss_pct`, `risk_manager.hard_stop_pct`. Walk-forward params: `train_months=12`, `test_months=3`, `step_months=6`.

## 4. Plan

Four stages. Run them in order. Each stage's commands are copy/paste-ready from the repo root (`/Users/milnerr/Projects/trading-bot-v3`).

### Stage 1 — Setup and buy-and-hold benchmark (~30 min)

**4.1 Verify data coverage.** One-liner per parquet:

```bash
PYTHONPATH=. python -c "import pandas as pd; df = pd.read_parquet('data/raw/spy_daily.parquet'); print('spy_daily', df.index.min(), df.index.max(), len(df))"
PYTHONPATH=. python -c "import pandas as pd; df = pd.read_parquet('data/raw/spy_1min.parquet'); print('spy_1min', df.index.min(), df.index.max(), len(df))"
PYTHONPATH=. python -c "import pandas as pd; df = pd.read_parquet('data/raw/vix_daily.parquet'); print('vix_daily', df.index.min(), df.index.max(), len(df))"
```

Confirm all three cover at least 2022-01-01 through 2025-12-31.

**4.2 Write `scripts/benchmark_buy_and_hold.py`.** Spec is in §5.1 below. Run it:

```bash
PYTHONPATH=. python scripts/benchmark_buy_and_hold.py
```

Output: `output/benchmarks/buy_and_hold_by_window.json` with per-window total return %, Sharpe, max DD %, and daily vol %.

**4.3 Sanity backtest.** One fold, one combo:

```bash
PYTHONPATH=. python scripts/run_walk_forward_backtest.py \
  --backtest-config docs/backtesting/configs/coarse_sweep_config.json \
  --run-name baseline_sanity \
  --fold-limit 1 \
  --params-limit 1
```

Confirm the run produces a non-empty `trades.csv` and a `metrics.json` with finite Sharpe, total return, and drawdown. If trades are empty, stop and document the cause; do not patch `src/`.

### Stage 2 — Coarse sweep (~30–60 min)

Run the 192-combo sweep as-is:

```bash
PYTHONPATH=. python scripts/run_walk_forward_backtest.py \
  --backtest-config docs/backtesting/configs/coarse_sweep_config.json \
  --run-name coarse_sweep
```

Output lands in `output/backtests/coarse_sweep_{timestamp}/`. Expect `parameter_surface.csv` (or equivalent per-combo summary), per-fold metrics, and an aggregate file.

**Analyse the surface.** Write `scripts/analyse_sweep.py` (spec in §5.3) and run:

```bash
PYTHONPATH=. python scripts/analyse_sweep.py \
  --run-dir output/backtests/coarse_sweep_{timestamp} \
  --output output/backtests/coarse_sweep_{timestamp}/analysis.md
```

The analysis script must:
- Load `parameter_surface.csv`.
- Filter to combos with `total_trades >= 20`.
- Compute the marginal effect on mean OOS Sharpe per lever (group-by lever value, take mean Sharpe).
- Rank the top 20 combos by mean OOS Sharpe.
- Identify the 2–3 best-performing values per lever; record them in `analysis.md`.

### Stage 3 — Fine sweep (~30–90 min)

**4.4 Tighten the grid.** Copy the template:

```bash
cp docs/backtesting/configs/fine_sweep_config.template.json docs/backtesting/configs/fine_sweep_config.json
```

Edit `parameter_grid` to focus on the best regions identified in Stage 2. Add **second-tier levers** from this menu (pick 2–3 to keep total combos in the 300–600 range):

- `risk_manager.vix_elevated_threshold`: `[30, 40, 50]`
- `risk_manager.vix_elevated_size_multiplier`: `[0.5, 1.0, 1.5]`
- `risk_manager.max_vix_regime_entry`: `[40, 60, 80]`
- `position_sizing.max_leverage`: `[2.0, 3.0, 4.0]`

**4.5 Run the fine sweep.**

```bash
PYTHONPATH=. python scripts/run_walk_forward_backtest.py \
  --backtest-config docs/backtesting/configs/fine_sweep_config.json \
  --run-name fine_sweep
```

**4.6 Select top 5.** From `output/backtests/fine_sweep_{timestamp}/parameter_surface.csv`, select the top 5 configs by mean OOS Sharpe subject to:
- `total_trades >= 20`
- `max_drawdown_pct > -10` (i.e. shallower than -10%)

Record the five configs as a JSON list of param overrides at `output/backtests/fine_sweep_{timestamp}/top5.json`.

### Stage 4 — Multi-window validation

**4.7 Windows.** Use the four windows in `docs/backtesting/configs/benchmark_windows.json`:

- **W1** — 2022 H2 bear
- **W2** — 2023 grind
- **W3** — 2024 H1 bull
- **W4** — 2025 H2 recent

**4.8 Write `scripts/run_fixed_config_backtest.py`** (spec in §5.2). It runs `EventReplayEngine` over `[start, end]` directly, with no walk-forward, applying a JSON param-override file.

**4.9 Run 5 × 4 = 20 backtests.** For each of the top 5 configs and each of the 4 windows:

```bash
PYTHONPATH=. python scripts/run_fixed_config_backtest.py \
  --strategy-config config/strategy_config.json \
  --param-overrides output/backtests/fine_sweep_{timestamp}/top5.json \
  --config-index 0 \
  --start 2022-07-01 \
  --end 2022-12-31 \
  --output-dir output/validation/cfg0_W1
```

Loop over `--config-index` 0..4 and the four `(start, end, label)` tuples from `benchmark_windows.json`.

**4.10 Build the final report.** Write `scripts/build_validation_report.py` (spec in §5.4) and run:

```bash
PYTHONPATH=. python scripts/build_validation_report.py \
  --validation-dir output/validation \
  --benchmark-file output/benchmarks/buy_and_hold_by_window.json \
  --output output/validation/FINAL_REPORT.md
```

The report must contain the 5×4 comparison table (each cell shows OOS vs buy-and-hold for the four metrics), per-window pass/fail flags, the gate verdict, and PNG equity curves for the winning config.

## 5. Scripts to create — full I/O spec

### 5.1 `scripts/benchmark_buy_and_hold.py`

**CLI**

```bash
python scripts/benchmark_buy_and_hold.py \
  [--daily-parquet data/raw/spy_daily.parquet] \
  [--windows docs/backtesting/configs/benchmark_windows.json] \
  [--output output/benchmarks/buy_and_hold_by_window.json]
```

**Imports**: `pandas as pd`, `numpy as np`, `json`, `argparse`, `pathlib.Path`, `math.sqrt`.

**Logic per window**:

```
close = daily.loc[start:end, 'close']
total_return_pct = 100 * (close.iloc[-1] / close.iloc[0] - 1)
daily_returns = close.pct_change().dropna()
sharpe = sqrt(252) * daily_returns.mean() / daily_returns.std(ddof=1)
equity_curve = (1 + daily_returns).cumprod()
max_drawdown_pct = 100 * (equity_curve / equity_curve.cummax() - 1).min()
daily_vol_pct = 100 * daily_returns.std(ddof=1)
```

**Output shape** (`output/benchmarks/buy_and_hold_by_window.json`):

```json
{
  "W1": {"start": "2022-07-01", "end": "2022-12-31", "total_return_pct": ..., "sharpe": ..., "max_drawdown_pct": ..., "daily_vol_pct": ...},
  "W2": {...},
  "W3": {...},
  "W4": {...}
}
```

### 5.2 `scripts/run_fixed_config_backtest.py`

**CLI**

```bash
python scripts/run_fixed_config_backtest.py \
  --strategy-config config/strategy_config.json \
  --param-overrides path/to/top5.json \
  --config-index 0 \
  --start 2022-07-01 \
  --end 2022-12-31 \
  --output-dir output/validation/cfg0_W1
```

**Imports**: `from src.backtest.event_replay import EventReplayEngine`, `from src.backtest.backtest_data_provider import BacktestDataProvider`, `from src.backtest.metrics import compute_metrics` (or the equivalent symbol in `src/backtest/metrics.py`), `json`, `argparse`, `pathlib.Path`, `pandas as pd`.

**Logic**:
1. Load `strategy_config.json` into a dict.
2. Load `param-overrides` JSON, pick the dict at `config-index`, and deep-merge it into the strategy config.
3. Instantiate `BacktestDataProvider` with the cached parquet files and the `[start, end]` window.
4. Instantiate `EventReplayEngine` with the merged strategy config and the data provider.
5. Run the engine over the full window (no walk-forward, no train/test split).
6. Write outputs to `--output-dir`: `trades.csv`, `daily_equity.csv`, `metrics.json`.

**`metrics.json` keys**: `total_return_pct`, `sharpe`, `max_drawdown_pct`, `total_trades`, `daily_vol_pct`, `win_rate`, plus the param-override dict for traceability.

### 5.3 `scripts/analyse_sweep.py`

**CLI**

```bash
python scripts/analyse_sweep.py --run-dir output/backtests/coarse_sweep_{timestamp} --output {run-dir}/analysis.md
```

**Imports**: `pandas as pd`, `numpy as np`, `json`, `argparse`, `pathlib.Path`.

**Logic**:
1. Load `parameter_surface.csv` from the run dir.
2. Filter `total_trades >= 20`.
3. For each lever column, group-by lever value and compute mean / median OOS Sharpe and mean OOS total return.
4. Rank all surviving combos by mean OOS Sharpe and emit the top 20.
5. For each lever, name the 2–3 best-performing values and propose tightened ranges for the fine sweep.
6. Write `analysis.md` with: top-20 table, per-lever marginal-effect tables, suggested fine-sweep grid.

### 5.4 `scripts/build_validation_report.py`

**CLI**

```bash
python scripts/build_validation_report.py \
  --validation-dir output/validation \
  --benchmark-file output/benchmarks/buy_and_hold_by_window.json \
  --output output/validation/FINAL_REPORT.md
```

**Imports**: `pandas as pd`, `numpy as np`, `json`, `argparse`, `pathlib.Path`, `matplotlib.pyplot as plt`.

**Logic**:
1. Walk `output/validation/cfg{0..4}_W{1..4}/metrics.json` and load all 20 result dicts.
2. Load buy-and-hold benchmarks.
3. Build a 5×4 table: rows = configs, columns = windows, cells = (OOS total return, OOS Sharpe, OOS max DD, trade count) vs buy-and-hold.
4. Apply the four-criterion gate per window. Mark each cell pass / fail.
5. For each config, count window passes. Flag any config with >=3 passes as a candidate winner. Pick the one with highest mean OOS Sharpe as **the** winner.
6. If a winner exists, plot per-window equity curves from `daily_equity.csv` alongside the SPY buy-and-hold curve; save PNGs to `output/validation/figures/`.
7. Write `FINAL_REPORT.md` with: gate verdict, winning config (or honest "no winner" statement), the 5×4 table, per-window pass/fail summary, embedded PNG links, and a short paragraph on what the result means.

## 6. Constraints (hard rules)

- **Do NOT modify any code in `src/backtest/`.** If something blocks you, document the blocker in `output/validation/BLOCKERS.md` and stop. Do not patch the engine, do not "fix" metric definitions, do not silently change defaults.
- **Do NOT call Alpaca during sweeps.** Use the cached parquet files only. Do not pass `--download-data` or `--force-redownload`.
- **Do NOT parallelise via `multiprocessing`.** The engine is fast enough sequentially after the perf fixes; parallel runs invalidate determinism guarantees and saturate the disk cache.
- **Determinism.** Same config + same data must produce the same result. Re-run the chosen winner once at the end to verify identical `metrics.json`.
- **Honesty.** If nothing beats buy-and-hold on >=3 of 4 windows, the report says so explicitly, with the full 5×4 table as evidence and a one-paragraph explanation of why (regime, sample size, lever ceiling).

## 7. Deliverables checklist

- [ ] `output/benchmarks/buy_and_hold_by_window.json` written.
- [ ] `scripts/benchmark_buy_and_hold.py` committed.
- [ ] Baseline sanity backtest produced non-empty trades.
- [ ] `output/backtests/coarse_sweep_{timestamp}/` contains 192 combo results.
- [ ] `scripts/analyse_sweep.py` committed; `analysis.md` written.
- [ ] `docs/backtesting/configs/fine_sweep_config.json` created with tightened ranges + 2–3 second-tier levers.
- [ ] `output/backtests/fine_sweep_{timestamp}/` contains 300–600 combo results.
- [ ] `output/backtests/fine_sweep_{timestamp}/top5.json` written.
- [ ] `scripts/run_fixed_config_backtest.py` committed.
- [ ] 20 validation runs under `output/validation/cfg{0..4}_W{1..4}/` complete.
- [ ] `scripts/build_validation_report.py` committed.
- [ ] `output/validation/FINAL_REPORT.md` written with gate verdict.
- [ ] Winning config (if any) re-run once for determinism check; results identical.

## 8. Done when

Exactly one of the following is true and the evidence is on disk:

1. **A winner exists.** `FINAL_REPORT.md` names a single config that clears the four-criterion gate on >=3 of 4 windows, includes the 5×4 table, links the equity-curve PNGs, and the determinism re-run produced identical metrics.
2. **No winner exists.** `FINAL_REPORT.md` explicitly states that buy-and-hold was not beaten on >=3 of 4 windows by any candidate, includes the same 5×4 table as evidence, and names the best config tried plus the reason it fell short.

No third option. No "promising but inconclusive" hedge.
