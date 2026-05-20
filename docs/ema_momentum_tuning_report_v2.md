# EMA momentum tuning report v2

Development window: **2026-02-18 → 2026-05-18** (90 days)  
Validation window: **2025-11-18 → 2026-02-17** (partial — see below)  
Constraints: `commission_pct=0.0025`, `BTC/USD`, `5m`, `fast_regime_only`, no HMM overlay.

Raw sweep data: `data/tuning/ema_v2_results.json` (15 dev runs).

---

## Metric audit

- **Profit factor issue found:** Yes. Discrete backtests write per-trade `net_pnl`, but `compute_performance_metrics()` only populated a `pnl` column for allocation-style trades (`delta_shares` / `exec_price`). Every discrete trade looked like $0 PnL, so **profit factor was always 0.0** even when net PnL was positive and trades had winners and losers.
- **Fix applied:** Added `compute_profit_factor()` in `backtest/performance.py` (gross wins / |gross losses|; `inf` when no losers). Discrete `strategy_quality` now uses trade-level `net_pnl`. JSON stores `profit_factor_raw` when infinite.
- **Tests added:** `tests/test_performance_metrics.py`

After the fix, baseline dev PF **1.22** (2 trades, one winner / one loser) is plausible; v1 reports showing **0.0** on positive runs should be treated as invalid.

---

## Baseline after audit

| Metric | Value |
|--------|------:|
| final_equity | 2000.24 |
| net_pnl | +0.24 |
| trades | 2 |
| gross_pnl | +0.84 |
| fees | -0.60 |
| net_win_rate | 50% |
| profit_factor | 1.22 |
| same_bar_exits | 1 |

**Main limitation:** Only **2 executed trades** in 90 days. Positive but not statistically usable. One same-bar exit (lower confidence for promotion).

---

## Bottleneck attribution

Baseline funnel (`strategy_filter_attribution.csv`, dev window):

| Filter | Count | Notes |
|--------|------:|-------|
| bars_checked | 14,201 | |
| trend_regime_pass | 3,196 | Bull/Bear only |
| ema_cross_pass | 133 | Rare cross events |
| volume_pass | 28 | **Major filter** after cross |
| macd_pass | 21 | |
| tp_distance_pass | 4 | Only 4 candidates with viable TP distance |
| fee_edge_pass | 2 | **Primary execution bottleneck** |
| signal_emitted / executed | 2 | |

**Interpretation**

- The strategy finds **~133 EMA crosses** in trend regimes, but **volume + MACD** collapse candidates to ~21.
- Among those, only **4** pass TP-distance (fixed ATR TP), and only **2** clear the **fee-edge gate** at default `atr_tp_multiple=1.0`.
- **Biggest bottleneck for trade count:** **`fee_edge_pass`** (and the fixed small ATR TP that feeds it), not ADX. `tp_distance_pass` caps candidates at 4; widening TP multiples raised `fee_edge_pass` to **3** and `executed` to **3**, but still far below the 5–8 trade promotion target.

---

## Exit-mode findings

| Mode | Net PnL | Trades | PF | fee_edge_pass | executed | same_bar | Notes |
|------|--------:|-------:|---:|--------------:|---------:|---------:|-------|
| atr_tp (baseline) | +0.24 | 2 | 1.22 | 2 | 2 | 1 | Default fixed TP |
| ema_cross_exit | -1.90 | 3 | 0.00 | 3 | 3 | 1 | +1 signal; **0% win rate**; 1 stop, 0 TP |
| trailing_atr (default 1.5×) | -1.73 | 3 | 0.00 | 3 | 3 | 1 | All 3 stopped out |

**Summary**

- Alternate exit modes **did increase `fee_edge_pass` and `executed` to 3** by using projected ATR edge (`fee_edge_atr_multiple=2.0`) instead of a tight fixed TP.
- They **did not improve expectancy**: all three trades lost net after fees; cross/trailing modes never hit take-profit.
- **Do not promote** `ema_cross_exit` or `trailing_atr` on this window without further exit logic work.

---

## Parameter findings

### atr_tp_multiple (extended sweep)

| TP mult | Net PnL | Trades | PF | fee_edge_pass | same_bar |
|--------|--------:|-------:|---:|--------------:|---------:|
| 1.25 | +0.77 | 3 | 1.71 | 3 | 1 |
| **1.5** | **+1.28** | **3** | **2.18** | 3 | 1 |
| 1.75 | -2.83 | 3 | 0.10 | 3 | 1 |
| 2.0 | -2.73 | 3 | 0.13 | 3 | 1 |
| 2.5 | -2.54 | 3 | 0.19 | 3 | 1 |
| 3.0 | -2.35 | 3 | 0.25 | 3 | 1 |

- **Sweet spot ~1.25–1.5× ATR TP:** one additional trade vs baseline, positive net, PF > 1.2.
- **≥1.75×:** still 3 trades but **net negative** (more stop-outs, fewer winning TP hits). Wider TP alone does not fix sample size or expectancy.

### adx_min / volume_multiple

Not re-swept in v2 (per brief: fix exit/fee viability first). v1 showed ADX/volume sweeps did not change executed count once CLI overrides worked.

### stop_multiple

Not varied in v2 pipeline.

### bear_bounce

| Setting | Net PnL | Trades | fee_edge_pass |
|---------|--------:|-------:|--------------:|
| true | +0.24 | 2 | 2 |
| false | +0.24 | 2 | 2 |

Bear bounce did not matter on this window (BearTrend PnL negligible).

---

## Top development candidates

Ranked by dev-window quality. **None meet promotion rules** (`trade_count >= 5`, preferred `>= 8`).

| Rank | Params | Final equity | Net PnL | Trades | Profit factor | Avg net trade | Same-bar exits | Notes |
|:---:|---|---:|---:|---:|---:|---:|---:|---|
| 1 | `--ema-atr-tp-multiple 1.5 --ema-exit-mode atr_tp` | 2001.28 | +1.28 | 3 | 2.18 | +0.43 | 1 | Best dev PnL/PF; still only 3 trades |
| 2 | `--ema-atr-tp-multiple 1.25 --ema-exit-mode atr_tp` | 2000.77 | +0.77 | 3 | 1.71 | +0.26 | 1 | Slightly weaker than 1.5× |
| 3 | baseline (`atr_tp=1.0`) | 2000.24 | +0.24 | 2 | 1.22 | +0.12 | 1 | Too few trades |
| — | `ema_cross_exit` / `trailing_atr` | &lt;2000 | negative | 3 | 0.00 | negative | 1 | More signals, all losers |

**Promotion flags:** All candidates fail **`trade_count >= 5`**. All have **`same_bar_exits <= 1`** but that alone is insufficient. Configs with only 2–3 trades are **not promotable** per brief.

---

## Validation results

Validation run on the best dev candidate (`atr_tp=1.5`, untouched OOS window):

| Candidate | Final equity | Net PnL | Trades | Profit factor | Passed? | Reason |
|---|---:|---:|---:|---:|---|---|
| tp=1.5, atr_tp | 1999.33 | -0.67 | 1 | 0.00 | **No** | 1 trade; negative net; does not confirm dev |

A second validation run (`tp=1.25`) was started but **not complete** at report time; dev ranking still favors 1.5×.

**Conclusion:** Dev improvement **does not hold** on the prior 90-day validation window.

---

## Full-window results

| Candidate | Final equity | Net PnL | Trades | Profit factor | Passed? | Reason |
|---|---:|---:|---:|---:|---|---|

**Not run.** No candidate passed dev + validation promotion rules. Per brief, full confirmation (`2024-01-01 → 2026-05-18`) is only for validated winners.

---

## Recommendation

- **keep EMA enabled:** Yes, as a **low-frequency experimental** strategy only — not as a core orchestrated leg.
- **best config (paper only):** `--ema-atr-tp-multiple 1.5 --ema-exit-mode atr_tp --ema-allow-bear-bounce false` (bear bounce immaterial). Do **not** treat as production default until trade count and OOS confirmation improve.
- **should it become default orchestrated strategy:** **No.** VWAP MR or other legs should remain primary; EMA lacks 5+ trade sample and failed validation.
- **risks:**
  - Same-bar exit on several configs (one TP often same-bar).
  - Fee gate + volume/MACD stack limits signals; loosening via cross/trailing increased count but **destroyed** net PnL.
  - Higher TP multiples ≥1.75× invert expectancy on this window.
- **next search space:**
  - New strategy design (e.g. separate signal path, partial size scale-in, or regime-specific fee-edge floor) rather than more threshold sweeps.
  - If continuing EMA: test **lower `fee_edge_atr_multiple`** only with **atr_tp** exits and measure whether extra trades stay net-positive on validation.
  - Consider **BullTrend-only** entries explicitly in code (bear bounce off already neutral here).

---

## Success condition assessment

| Criterion | Target | Best result (tp=1.5 dev) |
|-----------|--------|---------------------------|
| trade_count | ≥5 (prefer ≥8) | **3** — fail |
| net_pnl | > 0 | +1.28 dev / **-0.67** validation — fail OOS |
| profit_factor | > 1.2 | 2.18 dev / 0.00 validation — fail OOS |
| same_bar_exits | ≤ 1 | 1 — pass |
| positive expectancy after fees | yes | dev only |

**Verdict:** v2 **did not achieve** the success condition. Increasing `fee_edge_pass` via alternate exits raised trade count to **3** but not to **5+**, and non-`atr_tp` modes were net-negative. Recommend **pausing further parameter tuning** and treating EMA as **sparse experimental** until structural changes (not just wider TP or exit-mode labels) are designed.
