# Research report: BTC/USD local-low and VWAP reclaim

## Question
Does waiting for reclaim improve VWAP mean reversion versus entering on z-score alone?
Which reclaim trigger works best, and are reclaims viable in RangeCrab vs dangerous in BearTrend?

## Method
- **Data:** BTC/USD 5-minute bars via Alpaca; cached at `data/research/cache/btc_usd_5m.parquet`.
- **FastRegime:** Same classifier as production (`core/fast_regime.py`), persisted with bars.
- **Development windows:** 2024 Q1, 2024 Q3, 2025 Q1, 2026-02-18→2026-05-18.
- **Validation windows:** 2024 Q2, 2024 Q4, 2025 Q2, 2025 Q4.
- **Events:** local N-bar low + close above prior high; BB lower reclaim; VWAP-z extension + EMA9 reclaim;
  below VWAP + close above prior high; RSI(14) reclaim from <30; lower-wick exhaustion + bullish close.
- **Baselines:** direct entry when below VWAP and z ≤ threshold (VWAP-z and close-z, mirroring VWAP MR).
- **Lookbacks (local low):** [12, 24, 36, 48, 72, 96].
- **Z thresholds:** [-1.5, -2.0, -2.5].
- **Forward horizons:** [3, 6, 12, 24, 48] bars (15m–4h on 5m bars).
- **No HMM overlay, no strategy tuning, no RiskManager changes.**

## Outputs
- `data/research/reclaim_event_study.csv`
- `data/research/reclaim_event_summary.csv`
- `data/research/reclaim_event_report.md`

## Main findings
- **Sample:** 2,865,420 event records (2,865,420 validation, 1,905,680 development).
- **baseline_vwap_z_direct** (pooled validation, 24 bars, z≤-2 where applicable): mean return 0.0167%, hit+ 54.2%, hit≥0.45% 19.6%, hit≥0.75% 9.6%, n=34,552.
- **baseline_close_z_direct** (pooled validation, 24 bars, z≤-2 where applicable): mean return 0.0212%, hit+ 56.1%, hit≥0.45% 24.5%, hit≥0.75% 13.1%, n=4,171.
- **vwap_z_ema_reclaim** (pooled validation, 24 bars, z≤-2 where applicable): mean return 0.0117%, hit+ 53.2%, hit≥0.45% 17.3%, hit≥0.75% 8.1%, n=14,845.
- **vwap_z_ema_reclaim z=-2:** RangeCrab segments n≈10,094 mean≈-0.0026%; BearTrend n≈4,974 mean≈0.0276%.
- **Reclaim vs baseline (z≤-2, 24 bars, pooled validation):** direct VWAP-z entry mean ≈0.017% (n≈34.6k) vs VWAP-z+EMA9 reclaim mean ≈0.012% (n≈14.8k); close-z direct slightly higher hit rate (~56%) but smaller sample (n≈4.2k).
- **Fee hurdles:** hit rates above 0.45% are ~17–25% on validation; above 0.75% (1.5× 0.50% RT) are ~8–13% — most events do not clear edge gates.
- **Horizon / MFE:** RSI and local-low reclaims show best MFE/MAE at 24–48 bars; mean forward returns stay near zero at all horizons.
- **2026-02-18→2026-05-18** is development only; not a clean holdout (heavily used).

## Tables

### Top event types by mean forward return (validation, 24 bars)
| event_type | lookback_n | z_threshold | sample_count | mean_forward_return | hit_rate_positive | hit_rate_above_0_45pct | hit_rate_above_0_75pct |
| --- | --- | --- | --- | --- | --- | --- | --- |
| bb_lower_reclaim |  |  | 3122 | 0.0003 | 0.5458 | 0.2184 | 0.1079 |
| vwap_z_ema_reclaim |  | -2.0000 | 14845 | 0.0001 | 0.5318 | 0.1734 | 0.0810 |
| vwap_z_ema_reclaim |  | -2.5000 | 13244 | 0.0001 | 0.5310 | 0.1712 | 0.0811 |
| vwap_below_prior_high |  |  | 13610 | 0.0001 | 0.5206 | 0.1813 | 0.0867 |
| vwap_z_ema_reclaim |  | -1.5000 | 16406 | 0.0001 | 0.5297 | 0.1740 | 0.0809 |
| local_low_reclaim | 12.0000 |  | 840 | 0.0001 | 0.5190 | 0.1845 | 0.0869 |
| lower_wick_exhaustion |  |  | 7497 | 0.0000 | 0.5043 | 0.1866 | 0.0983 |
| local_low_reclaim | 24.0000 |  | 529 | -0.0000 | 0.5180 | 0.1928 | 0.0851 |
| local_low_reclaim | 72.0000 |  | 229 | -0.0002 | 0.5109 | 0.2052 | 0.1048 |
| local_low_reclaim | 36.0000 |  | 411 | -0.0002 | 0.5158 | 0.1776 | 0.0779 |
| local_low_reclaim | 48.0000 |  | 327 | -0.0002 | 0.5229 | 0.1865 | 0.0917 |
| rsi_reclaim |  |  | 1208 | -0.0004 | 0.5008 | 0.2219 | 0.1192 |
| local_low_reclaim | 96.0000 |  | 191 | -0.0004 | 0.5026 | 0.2147 | 0.1099 |


### Reclaim vs baseline (z ≤ -2.0, 24 bars)
| event_type | sample_count | mean_forward_return | median_forward_return | hit_rate_positive | hit_rate_above_0_30pct | hit_rate_above_0_75pct |
| --- | --- | --- | --- | --- | --- | --- |
| baseline_vwap_z_direct | 34552 | 0.0002 | 0.0005 | 0.5420 | 0.2834 | 0.0956 |
| vwap_z_ema_reclaim | 14845 | 0.0001 | 0.0003 | 0.5318 | 0.2576 | 0.0810 |
| baseline_close_z_direct | 4171 | 0.0002 | 0.0008 | 0.5605 | 0.3416 | 0.1314 |


### Best MFE/MAE ratio by event and horizon (validation)
| event_type | forward_horizon | mfe_mae_ratio |
| --- | --- | --- |
| rsi_reclaim | 48 | 3.7716 |
| rsi_reclaim | 24 | 3.6587 |
| local_low_reclaim | 48 | 3.5632 |
| rsi_reclaim | 3 | 3.2589 |
| rsi_reclaim | 12 | 2.7138 |
| local_low_reclaim | 24 | 2.5999 |
| rsi_reclaim | 6 | 2.5918 |
| bb_lower_reclaim | 6 | 2.4581 |
| vwap_below_prior_high | 48 | 2.4316 |
| local_low_reclaim | 12 | 2.4289 |


## Risks
- **Window dependence:** 2026 development window overlaps prior research.
- **Multiple comparisons:** many event × lookback × horizon combinations.
- **Fee sensitivity:** sub-0.45% mean returns rarely clear 1.5× round-trip gates.
- **Causal design:** events use closed bars only; no look-ahead in indicators.

## Recommendation
**No production strategy candidate.** Reclaim filters do not materially improve mean forward expectancy versus direct VWAP-z entries on validation windows, and fee-clearing hit rates remain too low for 0.45–0.75% gross hurdles.
If pursued offline: test **bb_lower_reclaim** or **RSI reclaim** with 24–48 bar hold analytics only — as research filters, not live defaults.