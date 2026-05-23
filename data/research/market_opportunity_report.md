# Research report: Market opportunity baseline

## Question
Does BTC/USD on 5-minute bars exhibit enough unconditional forward movement (before any entry signal) to support intraday long-only trading after realistic fee hurdles?

## Method
- **Data:** Alpaca crypto 5m OHLCV for `BTC/USD`, cached under `data/backtest_cache` (or user cache fallback).
- **Range:** 2024-01-01 through 2026-05-18 (labeled dev/val quarter windows plus outside periods).
- **Event model:** Every bar with a full forward window (no strategy entries).
- **Horizons (bars / minutes):** 3b/15m, 6b/30m, 12b/60m, 24b/120m, 48b/240m.
- **Segments:** FastRegime (3-bar persistence), ATR/ATR\_20 tertiles, VWAP side, EMA50 side, volume percentile tertile, hour UTC, research window tags.
- **Excursions:** MFE/MAE from bar close over each horizon (long-oriented).

## Outputs
- `data/research/market_opportunity_forward_returns.csv` — per-bar forward metrics.
- `data/research/market_opportunity_summary.csv` — aggregated segment × horizon stats.
- `data/research/market_opportunity_report.md` — this file.

## Main findings
- Unconditional sample: 244,113 bars with complete 48-bar forward windows.
- **3 bars (15 min):** median fwd 0.001%, hit>0 50.3%, hit≥0.30% 7.7%, hit≥0.45% 3.5%, MFE/MAE 4.42.
- **6 bars (30 min):** median fwd 0.002%, hit>0 50.4%, hit≥0.30% 13.1%, hit≥0.45% 6.9%, MFE/MAE 4.11.
- **12 bars (60 min):** median fwd 0.005%, hit>0 50.7%, hit≥0.30% 19.6%, hit≥0.45% 12.0%, MFE/MAE 4.18.
- **24 bars (120 min):** median fwd 0.013%, hit>0 51.3%, hit≥0.30% 26.5%, hit≥0.45% 18.6%, MFE/MAE 5.09.
- **48 bars (240 min):** median fwd 0.020%, hit>0 51.3%, hit≥0.30% 32.8%, hit≥0.45% 25.9%, MFE/MAE 4.71.
- Best unconditional MFE/MAE among horizons: **24 bars** (ratio 5.09).
- **Regimes with highest median 12-bar forward return:**
  - VolatileTransition: median 0.050% (n=659)
  - BearTrend: median 0.020% (n=23,094)
  - RangeCrab: median 0.007% (n=71,650)

## Tables

### All bars — horizon sweep

| horizon_bars | horizon_minutes | sample_count | median_forward_return | hit_rate_positive | hit_rate_above_0_30pct | hit_rate_above_0_45pct | hit_rate_above_0_60pct | hit_rate_above_0_75pct | mfe_mae_ratio |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 3 | 15 | 244,113 | 0.001% | 50.26% | 7.74% | 3.50% | 1.79% | 1.02% | 4.42 |
| 6 | 30 | 244,110 | 0.002% | 50.39% | 13.07% | 6.91% | 3.94% | 2.41% | 4.11 |
| 12 | 60 | 244,104 | 0.005% | 50.66% | 19.63% | 12.04% | 7.64% | 5.07% | 4.18 |
| 24 | 120 | 244,092 | 0.013% | 51.26% | 26.48% | 18.64% | 13.14% | 9.45% | 5.09 |
| 48 | 240 | 244,068 | 0.020% | 51.35% | 32.85% | 25.92% | 20.36% | 16.05% | 4.71 |

### FastRegime @ 12 bars

| segment_value | sample_count | median_forward_return | hit_rate_above_0_30pct | hit_rate_above_0_45pct | mfe_mae_ratio |
| --- | --- | --- | --- | --- | --- |
| VolatileTransition | 659 | 0.050% | 33.84% | 27.16% | 4.34 |
| BearTrend | 23,094 | 0.020% | 25.29% | 16.65% | 4.35 |
| RangeCrab | 71,650 | 0.007% | 17.07% | 9.58% | 3.49 |
| Neutral | 124,488 | 0.004% | 19.55% | 11.98% | 4.29 |
| BullTrend | 24,213 | -0.011% | 21.86% | 14.81% | 5.47 |

## Risks
- **Leakage:** Forward columns are shifted; features use only data ≤ bar close. 2026-02–2026-05 window was used heavily elsewhere — treat as exploratory, not holdout.
- **Fees:** Round-trip 0.30–0.50% taker stacks require moves above those levels; unconditional hit rates overstate tradability.
- **Long-only framing:** Adverse moves on shorts ignored; bear segments may look fine for longs by chance.
- **Volume zeros:** Some Alpaca crypto bars report `volume=0`; volume buckets are noisy.

## Recommendation
**Conditional yes for horizon research, not yet a strategy.** 12–48 bar horizons show better fee-clearing frequency and MFE/MAE than 3–6 bars. Next step: test *conditional* entries (e.g. BullTrend + above VWAP + mid vol) on 12–24 bar holds — not unconditional every-bar longs.
