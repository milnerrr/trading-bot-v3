# Research report: Fee and execution viability study

## Question
What behaviour was tested?

BTC/USD 5-minute event families were tested for forward-return durability against four taker-fee tiers, focusing on execution viability rather than strategy optimization.

## Method
Data used, windows, events, horizons, filters.

- Data: cached BTC/USD 5m OHLCV from existing backtest cache locations with existing fast-regime labels where available.
- Development windows: 2024 Q1, 2024 Q3, 2025 Q1, 2026-02-18 to 2026-05-18.
- Validation windows: 2024 Q2, 2024 Q4, 2025 Q2, 2025 Q4.
- Families: breakout, local low reclaim, VWAP reclaim, trend pullback, EMA momentum, BB squeeze, Donchian breakout.
- Horizons: 3, 6, 12, 24, 48 bars (15m, 30m, 1h, 2h, 4h).
- Fees tested: taker 0.25/0.20/0.15/0.10 with round-trip and 1.5x edge gates as requested.

## Outputs
Files generated.

- data/research/fee_viability_summary.csv
- data/research/fee_threshold_hit_rates.csv
- data/research/fee_viability_report.md

## Main findings
Concise interpretation.

- Viable at current 0.25% taker fees: none.
- Scale-viable (not current, but viable at lower fee tier): none.
- Not viable even at tested lower tiers: `vwap_reclaim`, `bb_squeeze`, `donchian_breakout`, `breakout`, `trend_pullback`, `local_low_reclaim`, `ema_momentum`.
- Insufficient evidence in current cached windows: none.

## Tables
Top event types by forward expectancy, hit rate, sample size.

| family | sample_count | mean_forward_return(12b val) | hit_rate_positive | pct>0.50% | pct>0.75% |
|---|---:|---:|---:|---:|---:|
| vwap_reclaim | 1723 | 0.0112% | 51.0% | 11.1% | 6.3% |
| bb_squeeze | 438 | 0.0058% | 46.1% | 11.4% | 7.8% |
| donchian_breakout | 5992 | -0.0041% | 46.5% | 11.6% | 6.6% |
| breakout | 5366 | -0.0066% | 46.2% | 11.8% | 6.9% |
| trend_pullback | 1517 | -0.0072% | 49.8% | 11.5% | 5.3% |

## Risks
Data leakage, low sample size, fee sensitivity, window dependence.

- Event labels are deterministic research proxies, not executable order logic; live fills and slippage can degrade edges.
- Several families can have sparse event counts in validation windows, increasing ranking instability.
- Fee sensitivity is high: many families lose viability when moving from 0.10%-0.15% back to 0.25% taker.
- 2026-02-18 to 2026-05-18 was used only as development context and is not treated as clean holdout.

## Recommendation
Should this become a strategy candidate? If yes, what exact entry candidate should be implemented next?

No strategy candidate recommendation at current evidence quality and fee assumptions.

Additional tier-reaching implications:
- To target taker `0.20%`, lowest implied average round-trip notional is `509.01 USD` per event cadence (family `donchian_breakout`); at 2,000 USD round-trips this tier needs `125` round-trips in 30 days.
- To target taker `0.15%`, lowest implied average round-trip notional is `10180.24 USD` per event cadence (family `donchian_breakout`); at 2,000 USD round-trips this tier needs `2500` round-trips in 30 days.
- To target taker `0.10%`, lowest implied average round-trip notional is `101802.40 USD` per event cadence (family `donchian_breakout`); at 2,000 USD round-trips this tier needs `25000` round-trips in 30 days.
