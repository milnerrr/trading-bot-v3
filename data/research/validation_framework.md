# Research report: Validation and anti-overfit framework

## Question

How should BTC/USD intraday strategy **candidates** be selected, tested, and promoted without overfitting, data leakage, or fee-optimistic bias—using only research artifacts (event studies, discrete backtests, sweeps) and **without** changing production defaults, `RiskManager`, or live-trading behaviour?

## Method

### Scope and constraints

| Constraint | Rule |
|------------|------|
| Asset | `BTC/USD` only |
| Bars | `5m` initially (`--signal-timeframe 5m`, `--mode validation`) |
| Direction | Long-only |
| Regime | **FastRegime** on 5m bars; **no HMM overlay** in research unless a brief explicitly requires it (`--fast-regime-only`) |
| Fees | Alpaca volume-tier taker fees; test four tiers (see below) |
| Production | Do not tune to maximise historical PnL; do not alter `config.RISK` or orchestrator defaults during research |
| Outputs | Deterministic scripts → CSV/JSON under `data/research/` |

### Data and cache

1. **OHLCV:** Use `data/backtest_cache/` via existing backtester cache (`config.BACKTEST.cache_enabled`, `--cache-dir`). Prefetch once:

   ```bash
   ASSET_MARKET=crypto python main.py --backtest \
     --asset-market crypto --symbols BTC/USD \
     --start 2023-01-01 --end 2025-12-31 \
     --mode validation --signal-timeframe 5m \
     --fast-regime-only --strategy ema_momentum \
     --commission-pct 0.0025
   ```

   (Strategy id is arbitrary for cache warm-up; no parameter selection on warmup span.)

2. **FastRegime:** Reuse the same 5m bars the discrete engine uses (`core/fast_regime.py`). Persist per-bar regime labels in event-study outputs (`regime_breakdown`).

3. **Contaminated window:** `2026-02-18` → `2026-05-18` is **diagnostic only** (EMA/BB/VWAP/Donchian sweeps already consumed it). Do not use it for holdout claims or unbiased validation.

### Calendar windows

Authoritative list: `data/research/walk_forward_window_plan.csv`.

| Role | Windows |
|------|---------|
| **Development** | 2024 Q1, 2024 Q3, 2025 Q1, plus diagnostic `2026-02-18..2026-05-18` (no promotion) |
| **Validation** | 2024 Q2, 2024 Q4, 2025 Q2, 2025 Q4 |
| **Final holdout** | 2023 full year (primary); optional `2026-01-01..2026-02-17` only after 2023 pass |

### Fee sensitivity matrix

| taker_fee | round_trip | edge_gate_1.5x | `--commission-pct` |
|-----------|------------|----------------|---------------------|
| 0.0025 | 0.0050 | 0.0075 | 0.0025 |
| 0.0020 | 0.0040 | 0.0060 | 0.0020 |
| 0.0015 | 0.0030 | 0.0045 | 0.0015 |
| 0.0010 | 0.0020 | 0.0030 | 0.0010 |

- **Event studies:** compute forward returns net of `round_trip` at each tier.
- **Discrete backtests:** pass matching `--commission-pct`; keep `min_expected_edge_vs_fees = 1.5` unchanged.
- **Alpaca tiers (30D USD volume):** Tier 1 ≤100k → 0.25% taker; Tier 2 ≤500k → 0.22%; Tier 3 ≤1M → 0.20%; Tier 8 ≥100M → 0.10%. See [Alpaca crypto fees](https://docs.alpaca.markets/us/docs/crypto-fees).

### Event-study forward horizons (5m)

| bars | wall clock |
|------|------------|
| 3 | 15 min |
| 6 | 30 min |
| 12 | 1 hour (primary) |
| 24 | 2 hours |
| 48 | 4 hours |

**Required metrics per event type × horizon × regime × fee tier:**

- `sample_count`
- `mean_forward_return`, `median_forward_return`, `p25_forward_return`, `p75_forward_return`
- `hit_rate_positive`
- `hit_rate_above_0_30pct`, `hit_rate_above_0_45pct`, `hit_rate_above_0_60pct`, `hit_rate_above_0_75pct`
- `max_favourable_excursion`, `max_adverse_excursion`, `mfe_mae_ratio`
- `regime_breakdown` (FastRegime counts and mean return)

Suggested output files:

- `data/research/<family>_event_study_summary.csv`
- `data/research/<family>_fee_sensitivity.csv`
- `data/research/<family>_regime_breakdown.csv`

### Rolling walk-forward design

**Principle:** Parameters are chosen using **development quarters only**; metrics that drive promotion are scored on **paired validation quarters** with **frozen** parameters.

```mermaid
flowchart LR
  subgraph dev [Development - tune bounds only]
    D1[2024 Q1]
    D2[2024 Q3]
    D3[2025 Q1]
  end
  subgraph val [Validation - frozen params]
    V1[2024 Q2]
    V2[2024 Q4]
    V3[2025 Q2]
    V4[2025 Q4]
  end
  subgraph hold [Final holdout - once]
    H[2023]
  end
  D1 --> V1
  D2 --> V2
  D3 --> V3
  D3 --> V4
  val --> H
```

**Fold rules (`wf_fold_*` in window plan):**

1. Fit / bound search on bars with `date < validation_start`.
2. Freeze best **pre-specified** grid cell (not “best PnL on full sample”).
3. Score OOS only on validation quarter dates.
4. Promotion requires **≥3 of 4** validation quarters positive (see checklist).

**Anti-leakage within a fold:**

- Signals use only closed 5m bars (`bar_index` strict less-than for fills in discrete engine).
- Event studies: event time `t`; forward returns from `t+1` onward.
- No peeking at validation-quarter labels during dev grid selection—use **median rank across dev quarters**, not sum of PnL.

### Minimum sample size rules

| Layer | Rule |
|-------|------|
| Event study (per event type) | `sample_count >= 200` pooled across dev quarters |
| Event study (per regime cell) | `sample_count >= 50` or collapse regime buckets |
| Discrete backtest (dev smoke) | `executed >= 8` per dev quarter at baseline params |
| Discrete backtest (validation) | `executed >= 8` per validation quarter |
| Discrete backtest (holdout) | `executed >= 15` on 2023 |
| Walk-forward promotion | ≥3/4 validation quarters pass |
| Paper trading | ≥10 fills over ≥20 calendar days |

If counts fall short, report **“insufficient sample”** and block promotion—do not lower thresholds post hoc.

### Robustness rules

1. **Pre-register** primary event definition and at most **two** tunable parameters before dev sweeps.
2. **One-factor first:** vary one parameter at a time on dev quarters; combined grids only inside narrowed bounds.
3. **No PnL maximisation objective:** rank candidates by `(median net_pnl, -same_bar_exits, trade_count)` on dev, not peak equity.
4. **Cross-quarter sign:** metric must be positive in ≥2 of 3 dev quarters to enter combined grid.
5. **Regime caps:** flag if >70% of events occur in one FastRegime label.

### Parameter stability checks

After selecting frozen params from dev:

1. Perturb each tuned knob by **±20%** (or next grid step).
2. Re-run **validation quarters only** (no re-tuning).
3. Pass if ≥3/4 validation windows still show `net_pnl >= 0`.

Artifact: `data/research/<family>_parameter_stability.csv` with columns `param`, `delta`, `window_id`, `net_pnl`, `trade_count`, `pass`.

### Fee sensitivity checks

1. **Event layer:** recompute hit rates and median forward return net of fees at all four tiers.
2. **Backtest layer:** re-run frozen config with `--commission-pct` ∈ {0.0025, 0.0020, 0.0015, 0.0010} on all `val_*` windows.
3. Pass orchestration gate if ≥3/4 validation windows remain `net_pnl >= 0` at 0.20% and 0.15% taker.

### Same-bar exit rules

- Discrete engine policy: `INTRADAY.same_bar_exit_policy` (default `conservative`—stop before TP on ambiguous bars).
- **Hard gate:** `same_bar_exits <= 1` per validation quarter; `<= 2` on final holdout.
- Event studies are not a substitute—same-bar pathology appears only in discrete simulation.
- If `same_bar_exits` scales with trade count, treat as **entry-timing defect**; block orchestration until fixed.

### Outlier trade dependency checks

From `trade_log.csv` on each validation window:

1. Identify top 1 trade by `net_pnl`.
2. Recompute pooled validation `net_pnl` without that trade.
3. Fail if pooled net becomes ≤ 0.

Artifact: `data/research/<family>_outlier_dependency.csv`.

### Final holdout policy

| Order | Action |
|-------|--------|
| 1 | Pass all four `val_*` quarters with frozen params |
| 2 | Pass parameter stability + fee sensitivity + outlier checks |
| 3 | **Single** run on `holdout_2023` (2023-01-01 .. 2023-12-31) |
| 4 | Optional secondary: `holdout_2026_pre_recent` only if 2023 pass documented |

Never tune on holdout. Never cite `dev_2026_recent` as confirmation.

### Paper trading promotion criteria

See Stage 3 in `promotion_gate_checklist.md`: holdout pass, 20+ days paper, ≥10 fills, slippage ≤1.25× backtest, drawdown <3%, FastRegime distribution sanity.

### Exact CLI validation path (discrete / live-parity)

```bash
ASSET_MARKET=crypto python main.py --backtest \
  --asset-market crypto \
  --symbols BTC/USD \
  --start <YYYY-MM-DD> \
  --end <YYYY-MM-DD> \
  --mode validation \
  --strategy <orchestrated|vwap_mr|ema_momentum|bb_squeeze|donchian_breakout|...> \
  --signal-timeframe 5m \
  --commission-pct 0.0025 \
  --fast-regime-only \
  --compare
```

**Outputs per run** (`backtest_logs/<stamp>_BTC_USD/`):

| File | Use |
|------|-----|
| `run_metadata.json` | `strategy_quality`, `discrete_engine`, mode, fees |
| `strategy_filter_attribution.csv` | Funnel leakage / fee-edge bottlenecks |
| `trade_log.csv` | Outlier dependency, regime PnL |
| `rejected_signals.csv` | Risk reject codes |

Copy summaries into `data/research/<family>_validation_summary.csv` after each gate stage.

### Fast sweep harness (existing pattern)

Reuse patterns from `scripts/ema_momentum_tune.py` and `scripts/run_bb_squeeze_sweeps.py`:

- Dev-window only loops
- Write `data/tuning/<family>_dev_results.csv` + JSON
- **Do not** auto-promote on best `final_equity`
- Tag runs with `window_id` from `walk_forward_window_plan.csv`

Donchian-style combined grids (remote branch) are acceptable for **exploration** on dev quarters only; promotion still requires validation checklist.

### Recommended file / report structure

```text
data/research/
  validation_framework.md          # This document
  walk_forward_window_plan.csv     # Calendar + WF folds
  promotion_gate_checklist.md      # Stage gates
  README.md                        # Index of active studies (optional)

  # Per candidate family <family>:
  <family>_spec.md                 # Event definition (Stage 0)
  <family>_event_study_summary.csv
  <family>_fee_sensitivity.csv
  <family>_regime_breakdown.csv
  <family>_parameter_stability.csv
  <family>_outlier_dependency.csv
  <family>_validation_summary.csv  # One row per window_id × fee tier
  <family>_research_report.md      # Standard report template

data/tuning/                       # Sweep artefacts (existing)
  <family>_dev_results.csv
  <family>_dev_results.json
```

Standard report template (`<family>_research_report.md`):

1. Question  
2. Method (data, windows, events, horizons, filters)  
3. Outputs (files)  
4. Main findings  
5. Tables (top events by expectancy / hit rate / n)  
6. Risks (leakage, low n, fees, window dependence)  
7. Recommendation (implement Y/N; exact entry candidate if yes)

---

## Outputs

| File | Description |
|------|-------------|
| `data/research/validation_framework.md` | Process design (this file) |
| `data/research/walk_forward_window_plan.csv` | Dev / val / holdout / WF fold calendar |
| `data/research/promotion_gate_checklist.md` | Stage gates with thresholds |

---

## Main findings

1. **Quarterly dev/val alternation** (2024–2025) gives four OOS checks while keeping a **clean 2023 holdout** and explicitly marking **2026-02-18..2026-05-18** as contaminated.
2. **Event studies must precede implementation**—filter-attribution pass rates from backtests are not enough to prove forward edge after fees.
3. **Fee and same-bar gates** are the dominant failure modes in existing tuning (VWAP, BB squeeze, Donchian)—orchestration promotion must require multi-tier fee and same-bar checks, not single-window PnL.
4. **HMM overlay is out of scope** for default research path; use `--fast-regime-only` so validation matches the stated FastRegime-first architecture.
5. **Existing CLI + cache + sweep scripts** are sufficient; the gap is **process discipline** (frozen params, holdout once, checklist), not new live behaviour.

---

## Tables

### Promotion stages vs gates (summary)

| Stage | Must pass | Key thresholds |
|-------|-----------|----------------|
| **Before implementation** | E0.* event study | n≥200, median fwd >0 @ 12 bars, fee tier robustness |
| **Before default orchestration** | O2.* validation | 4/4 val quarters net>0, PF≥1.15, fees≤gross, stability ±20% |
| **Before paper trading** | P3.* holdout + paper | 2023 holdout pass, 20d paper, ≥10 fills |
| **Before live trading** | L4.* ops + sign-off | Paper complete, ramp, kill switches, fee tier realism |

Detailed checklist: `promotion_gate_checklist.md`.

### Walk-forward folds

| fold | Develop (in-sample) | Validate (OOS) |
|------|---------------------|----------------|
| wf_fold_1 | 2024 Q1 | 2024 Q2 |
| wf_fold_2 | 2024 Q3 | 2024 Q4 |
| wf_fold_3 | 2025 Q1 | 2025 Q2 |
| wf_fold_4 | 2025 Q1 | 2025 Q4 |

---

## Risks

| Risk | Mitigation |
|------|------------|
| Data leakage | Event at `t`, returns from `t+1`; frozen params on val/holdout |
| Low sample size | Hard minimum n; block promotion |
| Fee optimism | Four-tier matrix; net-of-fee event returns |
| Window dependence | 4 val quarters + 2023 holdout; report per FastRegime |
| Contaminated 2026 dev window | Diagnostic only; exclude from promotion |
| Same-bar stops | Discrete engine gate; cap same_bar_exits |
| Outlier PnL | Drop-top-trade test on validation |
| HMM non-stationarity | Omit HMM unless brief requires; document if added later |
| Sweep overfitting | One-factor dev → narrow grid → val only |

---

## Recommendation

**Do not promote any strategy candidate to default orchestration, paper, or live** until the checklist in `promotion_gate_checklist.md` is satisfied on the **2024–2025 validation quarters** with frozen parameters and a **single 2023 holdout** run.

**Next research actions (no production changes):**

1. Run event studies on dev quarters for each signal family; write `<family>_event_study_summary.csv`.
2. Record validation backtests per `val_*` window with `--fast-regime-only` and four fee tiers where relevant.
3. Only after Stage 0 passes should a new entry module be implemented—and only behind explicit `--strategy <id>`, not default orchestration.

---

## Answers — promotion gates by stage

### What gates must a candidate pass **before implementation**?

All **Stage 0 (E0.\*)** gates in `promotion_gate_checklist.md`: sufficient event sample (≥200), positive median forward return at 12 bars, acceptable tails and MFE/MAE, FastRegime breakdown not concentrated in one bucket, fee sensitivity at ≥3 of 4 taker tiers, and **no** tuning on validation/holdout or contaminated `2026-02-18..2026-05-18` for discovery claims.

### What gates must it pass **before default orchestration**?

All **Stage 2 (O2.\*)** gates: pass **each** of 2024 Q2, 2024 Q4, 2025 Q2, 2025 Q4 with frozen parameters (`net_pnl > 0`, ≥8 trades, PF≥1.15, fees≤gross, same-bar≤1), parameter stability ±20%, fee sensitivity on validation, outlier-trade robustness, ≥3/4 walk-forward folds positive, solo-strategy validation before `orchestrated`.

### What gates must it pass **before paper trading**?

All **Stage 3 (P3.\*)** gates: **2023 final holdout** pass, then ≥20 calendar days paper/dry-run with ≥10 fills, slippage within 1.25× backtest, drawdown <3%, FastRegime distribution sane. Implementation (Stage 1) must already be complete.

### What gates must it pass **before live trading**?

All **Stage 4 (L4.\*)** gates: paper stage complete, capital ramp, kill switches verified, live fee tier realistic (or profitable at next higher tier), ops runbook and explicit human sign-off. No change to `RiskManager` thresholds as part of promotion.
