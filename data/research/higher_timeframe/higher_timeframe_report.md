# Higher-timeframe BTC/USD opportunity audit

## Question
Does BTC/USD become more tradeable on 15m, 30m, or 1h bars compared with 5m?

## Method
Data, resampling, windows, event families, horizons, fees, leakage controls.

- Data source: cached BTC/USD 5m OHLCV only, merged/deduplicated across cache files.
- Resampling for 15m/30m/1h uses closed bars with open=first, high=max, low=min, close=last, volume=sum.
- Fast-regime-only framing: no HMM overlay used; fast regime labels come from 5m classifier and are carried forward.
- Discovery uses development + validation windows; `dev_2026_recent` is diagnostic-only and excluded from Stage 0 promotion gates.
- Holdout 2023 is not used for discovery/scoring.
- Long-only forward returns with horizon-specific MFE/MAE and fee tier sensitivity at Alpaca taker tiers.

## Outputs
Files generated.

- data/research/higher_timeframe/higher_timeframe_event_study.csv
- data/research/higher_timeframe/higher_timeframe_event_summary.csv
- data/research/higher_timeframe/higher_timeframe_fee_sensitivity.csv
- data/research/higher_timeframe/higher_timeframe_regime_breakdown.json
- data/research/higher_timeframe/higher_timeframe_stage0_scorecard.csv
- data/research/higher_timeframe/higher_timeframe_report.md

## Timeframe comparison
| Timeframe | Best event family | Best horizon | Median return | Hit > 0.75% | MFE/MAE | Stage 0 classification |
|---|---|---:|---:|---:|---:|---|
| 5m | local_low_reclaim / ema9_reclaim_after_extension | 4.0h | 1.99% | 100.00% | 13.489 | insufficient_sample |
| 15m | local_low_reclaim / ema9_reclaim_after_extension | 1.0h | 0.32% | 28.57% | 3.663 | insufficient_sample |
| 30m | local_low_reclaim / ema9_reclaim_after_extension | 2.0h | 0.45% | 41.18% | 2.005 | insufficient_sample |
| 1h | simple_regime_baseline / fast_regime_state_VolatileTransition | 8.0h | 0.98% | 100.00% | 4.868 | insufficient_sample |

## Top Stage 0 candidates
| Rank | Timeframe | Event | Lookback | Horizon | Sample | Median | P25 | Hit > 0.75% | MFE/MAE | Fee tier | Classification |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| 1 | 1h | simple_regime_baseline / fast_regime_state_VolatileTransition | 0 | 24.0h | 18 | 0.69% | -0.56% | 61.11% | 1.066 | 0.25/0.20/0.15/0.10 | insufficient_sample |
| 2 | 1h | simple_regime_baseline / fast_regime_state_VolatileTransition | 0 | 4.0h | 18 | 0.91% | -0.07% | 50.00% | 1.460 | 0.25/0.20/0.15/0.10 | insufficient_sample |
| 3 | 30m | simple_regime_baseline / fast_regime_state_VolatileTransition | 0 | 8.0h | 37 | 1.22% | 0.10% | 67.57% | 1.023 | 0.25/0.20/0.15/0.10 | insufficient_sample |
| 4 | 1h | breakout_local_high_continuation / range_compression_then_high_breakout | 24 | 24.0h | 36 | 0.28% | -0.88% | 38.89% | 1.339 | 0.25/0.20/0.15/0.10 | insufficient_sample |
| 5 | 1h | simple_regime_baseline / fast_regime_state_VolatileTransition | 0 | 12.0h | 18 | 0.72% | -0.16% | 50.00% | 1.094 | 0.25/0.20/0.15/0.10 | insufficient_sample |
| 6 | 1h | simple_regime_baseline / fast_regime_state_VolatileTransition | 0 | 8.0h | 18 | 1.30% | -0.51% | 61.11% | 1.084 | 0.25/0.20/0.15/0.10 | insufficient_sample |
| 7 | 1h | local_low_reclaim / rsi_reclaim | 4 | 24.0h | 24 | 1.25% | -0.69% | 54.17% | 0.903 | 0.25/0.20/0.15/0.10 | insufficient_sample |
| 8 | 1h | local_low_reclaim / rsi_reclaim | 8 | 24.0h | 24 | 1.25% | -0.69% | 54.17% | 0.903 | 0.25/0.20/0.15/0.10 | insufficient_sample |
| 9 | 1h | local_low_reclaim / rsi_reclaim | 12 | 24.0h | 24 | 1.25% | -0.69% | 54.17% | 0.903 | 0.25/0.20/0.15/0.10 | insufficient_sample |
| 10 | 1h | local_low_reclaim / rsi_reclaim | 24 | 24.0h | 24 | 1.25% | -0.69% | 54.17% | 0.903 | 0.25/0.20/0.15/0.10 | insufficient_sample |

## Validation window stability
| Candidate | val_2024_q2 | val_2024_q4 | val_2025_q2 | val_2025_q4 | Passed windows |
|---|---:|---:|---:|---:|---:|
| 1h:fast_regime_state_VolatileTransition:0:24 | -2.57% | n/a | -0.23% | -1.10% | 0 |
| 1h:fast_regime_state_VolatileTransition:0:4 | -1.07% | n/a | -0.05% | -0.32% | 0 |
| 30m:fast_regime_state_VolatileTransition:0:16 | -0.86% | n/a | -0.39% | -0.60% | 0 |
| 1h:range_compression_then_high_breakout:24:24 | -2.99% | 1.25% | 0.48% | -0.18% | 0 |
| 1h:fast_regime_state_VolatileTransition:0:12 | -1.92% | n/a | 0.38% | -0.76% | 0 |
| 1h:fast_regime_state_VolatileTransition:0:8 | -1.98% | n/a | 0.98% | -0.74% | 0 |
| 1h:rsi_reclaim:4:24 | 0.27% | -0.03% | -0.81% | -0.96% | 0 |
| 1h:rsi_reclaim:8:24 | 0.27% | -0.03% | -0.81% | -0.96% | 0 |
| 1h:rsi_reclaim:12:24 | 0.27% | -0.03% | -0.81% | -0.96% | 0 |
| 1h:rsi_reclaim:24:24 | 0.27% | -0.03% | -0.81% | -0.96% | 0 |

## Fee sensitivity
| Candidate | 0.25% taker | 0.20% taker | 0.15% taker | 0.10% taker | Classification |
|---|---:|---:|---:|---:|---|
| 1h:fast_regime_state_VolatileTransition:0:24 | -1.94% | -1.84% | -1.74% | -1.64% | insufficient_sample |
| 1h:fast_regime_state_VolatileTransition:0:4 | -1.01% | -0.91% | -0.81% | -0.71% | insufficient_sample |
| 30m:fast_regime_state_VolatileTransition:0:16 | -1.14% | -1.04% | -0.94% | -0.84% | insufficient_sample |
| 1h:range_compression_then_high_breakout:24:24 | -0.41% | -0.31% | -0.21% | -0.11% | insufficient_sample |
| 1h:fast_regime_state_VolatileTransition:0:12 | -1.49% | -1.39% | -1.29% | -1.19% | insufficient_sample |
| 1h:fast_regime_state_VolatileTransition:0:8 | -1.46% | -1.36% | -1.26% | -1.16% | insufficient_sample |

## Main findings
Concise interpretation.

- Timeframe lift vs 5m baseline: none clearly better on current validation evidence.
- Breakout family average validation return at higher TFs: 0.02%.
- Next-bar-confirmed breakout relative strength: 0.01% vs breakout-family average 0.01%.
- Reclaim events improvement vs 5m baseline: 0.01%.
- Pullback events improvement vs 5m baseline: -0.01%.
- Best observed MFE/MAE among primary horizons (1h/2h/4h/8h): 4.0h.

## Risks
Data leakage, resampling artefacts, low sample size, fee sensitivity, window dependence.

- Some event definitions are proxy research filters and may not map 1:1 to executable production entries.
- Resampling reduces microstructure noise but can hide intrabar path effects relevant to stops and fills.
- Sparse event combinations can appear strong in one window and decay in validation.
- Fee viability is highly sensitive to round-trip assumptions and trade frequency.

## Recommendation
Should any higher-timeframe event become an implementation candidate?
If yes, specify exact timeframe, event definition, lookback, confirmation, and horizon.

- No higher-timeframe event currently meets Stage 0 promotion gates at required fee viability.

### Specific answers
- Is 15m, 30m, or 1h materially better than 5m? No material and robust improvement yet.
- Which event family improves the most with higher timeframe? `local_low_reclaim`.
- Does next-bar-confirmed breakout still look best? Yes based on validation mean return.
- Do reclaim or pullback events improve at higher timeframe? Reclaim: 0.01%, Pullback: -0.01%.
- Which horizon gives the best MFE/MAE? `4.0h` in this study.
- Are any candidates viable at current 0.25% taker fees? No.
- Are any candidates scale-only viable at 0.15% or 0.10%? No
- Should we implement a higher-timeframe strategy module next? No, continue research before implementation.
