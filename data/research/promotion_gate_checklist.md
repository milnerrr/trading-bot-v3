# Promotion gate checklist — BTC/USD intraday research

Use this checklist for **every** candidate family (breakout, local low reclaim, VWAP reclaim, trend pullback, EMA momentum, BB squeeze, Donchian breakout, etc.). A box is checked only when the gate is **passed on recorded artifacts** under `data/research/` or `data/tuning/` — not from memory or a single profitable window.

**Research defaults (do not change for promotion tests):**

- Symbol: `BTC/USD`
- Bars: `5m` (`--signal-timeframe 5m`, `--mode validation`)
- Long-only
- **No HMM overlay** unless a written research brief explicitly requires it (`--fast-regime-only`)
- Baseline fee run: `--commission-pct 0.0025` (0.25% taker/side → 0.50% round trip → 0.75% edge gate at 1.5×)
- Production `RiskManager` and `config.RISK` unchanged during research

**Canonical CLI skeleton:**

```bash
ASSET_MARKET=crypto python main.py --backtest \
  --asset-market crypto \
  --symbols BTC/USD \
  --start <START> \
  --end <END> \
  --mode validation \
  --strategy <strategy_id> \
  --signal-timeframe 5m \
  --commission-pct 0.0025 \
  --fast-regime-only \
  --compare
```

---

## Stage 0 — Event study (before implementation)

*Purpose: decide whether a signal family deserves a strategy module at all.*

| ID | Gate | Threshold / rule | Evidence artifact |
|----|------|------------------|-------------------|
| E0.1 | Window hygiene | Development work only on `dev_*` rows in `walk_forward_window_plan.csv`; never tune on `val_*` or `holdout_*` | Window plan + run metadata `start`/`end` |
| E0.2 | Minimum events | `sample_count >= 200` per primary event type (pooled dev quarters) | `*_event_study_summary.csv` |
| E0.3 | Fee-aware hit rate | `hit_rate_above_0_75pct >= 35%` at 0.25% taker on **forward gross** returns (before costs) | Event study CSV, fee tier column |
| E0.4 | Median edge | `median_forward_return > 0` at horizon 12 bars (1h) for primary event | Event study CSV |
| E0.5 | Tail risk | `p25_forward_return > -0.60%` at horizon 12 (not dominated by left tail) | Event study CSV |
| E0.6 | MFE/MAE | `mfe_mae_ratio >= 1.10` at horizon 12 | Event study CSV |
| E0.7 | Regime stability | No single FastRegime bucket > 70% of edge; BullTrend/BearTrend/RangeCrab each reported | `regime_breakdown` in event study |
| E0.8 | Fee sensitivity | Pass E0.3–E0.6 at **at least 3 of 4** fee tiers (0.25%, 0.20%, 0.15%, 0.10% taker) using net-of-fee forward returns | `fee_sensitivity_*.csv` |
| E0.9 | Contamination | No parameter sweep on `dev_2026_recent` used to claim “discovery” | Research log |

**Stage 0 outcome:** If E0.2–E0.8 fail → **do not implement**; refine event definition or abandon family.

---

## Stage 1 — Implementation (module + unit tests, not orchestration)

*Purpose: code exists and matches the researched entry; still off by default.*

| ID | Gate | Threshold / rule | Evidence artifact |
|----|------|------------------|-------------------|
| I1.1 | Spec traceability | Entry rules match Stage 0 event definition document | `data/research/<family>_spec.md` |
| I1.2 | Unit tests | Strategy tests pass: `pytest tests/test_<strategy>.py -v` | CI / local log |
| I1.3 | Metadata contract | Emits required intraday metadata keys (`expected_edge_pct`, `estimated_round_trip_fee_pct`, …) | Unit test + sample signal |
| I1.4 | Fee emission gate | Strategy-level `fee_edge_pass` uses same 1.5× round-trip rule as `RiskManager` (no weaker pre-filter) | Filter attribution |
| I1.5 | Dev backtest smoke | One `--fast-regime-only` dev quarter completes without plumbing errors | `backtest_logs/*/run_metadata.json` |
| I1.6 | Sample on dev | `executed >= 8` on **one** dev quarter at baseline params (not optimised) | `strategy_quality.trade_count` |
| I1.7 | Same-bar policy | `same_bar_exits <= 1` on that dev smoke run | `strategy_quality.same_bar_exits` |

**Stage 1 outcome:** Merge strategy behind explicit `--strategy <id>` only; **do not** add to default `INTRADAY.enabled_strategies`.

---

## Stage 2 — Default orchestration

*Purpose: candidate may run alongside EMA/VWAP in orchestrated mode.*

| ID | Gate | Threshold / rule | Evidence artifact |
|----|------|------------------|-------------------|
| O2.1 | Validation fold pass | **All four** `val_*` quarters: `net_pnl > 0`, `trade_count >= 8`, `profit_factor >= 1.15` | Per-window `run_metadata.json` |
| O2.2 | Fee drag | On each val window: `fees <= gross_pnl` (fees must not exceed gross) | `strategy_quality` |
| O2.3 | Average trade | `average_net_trade > 0` on each val window | `strategy_quality` |
| O2.4 | Same-bar | `same_bar_exits <= 1` per val window | `strategy_quality` |
| O2.5 | Parameter stability | ±20% perturbation on **at most two** tuned knobs: ≥3/4 val windows still `net_pnl >= 0` | `parameter_stability_*.csv` |
| O2.6 | Fee sensitivity (backtest) | Re-run best frozen config at 0.20% and 0.15% taker: ≥3/4 val windows `net_pnl >= 0` | Sweep summary CSV |
| O2.7 | Outlier dependency | Removing best single trade: val pooled `net_pnl` still `> 0` | `outlier_dependency_*.csv` |
| O2.8 | Walk-forward consistency | ≥3/4 `wf_fold_*` folds positive `net_pnl` with frozen params | Walk-forward summary |
| O2.9 | No contaminated promotion | Promotion decision **not** based solely on `dev_2026_recent` | Checklist sign-off |
| O2.10 | Orchestrator isolation | Solo strategy val runs pass before `orchestrated` combined run | Compare metadata |

**Stage 2 outcome:** Add to `INTRADAY.enabled_strategies` only after O2.1–O2.10; document config in research report.

---

## Stage 3 — Paper trading

*Purpose: live data path, no capital risk; still no default live orders.*

| ID | Gate | Threshold / rule | Evidence artifact |
|----|------|------------------|-------------------|
| P3.1 | Final holdout | Frozen params on `holdout_2023`: `net_pnl > 0`, `trade_count >= 15`, `profit_factor >= 1.10` | Holdout run metadata |
| P3.2 | Holdout same-bar | `same_bar_exits <= 2` on holdout | `strategy_quality` |
| P3.3 | Paper duration | ≥ 20 **calendar days** paper/dry-run with Alpaca paper keys | Ops log |
| P3.4 | Paper trade count | ≥ 10 paper fills (or documented broker rejections with zero unintended live) | Trade log |
| P3.5 | Live-parity checks | Signals on 5m cadence; fee-edge rejections logged; no silent bypass of `RiskManager` | `data/logs/` |
| P3.6 | Slippage stress | Paper average slippage + fees ≤ 1.25× backtest assumption | Manual review |
| P3.7 | Drawdown | Paper max intraday drawdown < 3% of equity | Monitoring state |
| P3.8 | Regime log | FastRegime distribution within 2× of backtest val quarters | Dashboard / logs |

**Stage 3 outcome:** Enable in paper profile only (`--dry-run` or paper account); **not** live.

---

## Stage 4 — Live trading

*Purpose: real orders with sized capital.*

| ID | Gate | Threshold / rule | Evidence artifact |
|----|------|------------------|-------------------|
| L4.1 | Paper success | All P3.* gates passed | Signed checklist |
| L4.2 | Capital ramp | Start ≤ 25% of target allocation for 30 days | Ops runbook |
| L4.3 | Kill switches | Daily/weekly loss halts tested in paper | `config.RISK` review (no weakening) |
| L4.4 | Fee tier realism | Live 30D volume supports assumed taker tier OR strategy still profitable at **next higher** tier | Alpaca dashboard |
| L4.5 | Incident runbook | Reject spikes, same-bar exits, feed gaps documented | Runbook |
| L4.6 | Human sign-off | Explicit written approval after holdout + paper | External to repo |

**Stage 4 outcome:** Live enable per symbol/strategy flag; orchestration weight ≤ agreed cap.

---

## Quick reference — which gates apply where?

| Stage | Implementation (code) | Default orchestration | Paper trading | Live trading |
|-------|-------------------------|----------------------|---------------|--------------|
| Event study E0.* | Required | — | — | — |
| Implementation I1.* | Required | — | — | — |
| Orchestration O2.* | — | Required | — | — |
| Paper P3.* | — | — | Required | — |
| Live L4.* | — | — | — | Required |

---

## Fee tiers to test (frozen matrix)

| taker_fee | round_trip | edge_gate_1_5x | CLI `--commission-pct` |
|-----------|------------|----------------|-------------------------|
| 0.0025 | 0.0050 | 0.0075 | 0.0025 |
| 0.0020 | 0.0040 | 0.0060 | 0.0020 |
| 0.0015 | 0.0030 | 0.0045 | 0.0015 |
| 0.0010 | 0.0020 | 0.0030 | 0.0010 |

Event studies: apply net-of-fee forward returns at each tier. Backtests: pass `--commission-pct` matching tier; do **not** change `config.RISK.min_expected_edge_vs_fees`.

---

## Forward horizons (5m bars)

| bars | wall clock | Use |
|------|------------|-----|
| 3 | 15 min | Micro follow-through |
| 6 | 30 min | Short intraday |
| 12 | 1 hour | Primary gate horizon (E0.4) |
| 24 | 2 hours | Medium hold |
| 48 | 4 hours | Upper intraday bound |

---

## Sign-off template

```text
Candidate family:
Frozen parameter set (hash or JSON):
Development windows used:
Validation windows passed (list):
Holdout result:
Contaminated windows excluded (confirm dev_2026_recent not used for promotion):
Approved for: [ ] implementation  [ ] orchestration  [ ] paper  [ ] live
Approver / date:
```
