# VWAP tuning report

## Baseline
- final_equity: 1997.17
- net_pnl: -2.83
- trades: 7
- gross_pnl: -0.74
- fees: 2.10
- net_win_rate: 14.3%
- main failure mode: very sparse signal emission after fee-edge filtering, then 6 stops and 1 take-profit; fees exceeded gross edge.

## One-factor sweep findings
- zscore_entry: stricter entries reduced losses but cut trade count to 2; looser entries increased trades and worsened net PnL.
- adx_max: 15 was least bad at -0.84 net PnL on 4 trades; wider ADX admitted more losing trades.
- atr_stop_multiple: all tested stops were net negative; 1.0 was least bad but introduced 1 same-bar exit.
- tp_mode: half_vwap improved versus vwap but still lost money; fixed_atr produced no default one-factor trades because the fee-edge gate filtered signals.
- fixed_tp_atr_multiple: no trades at baseline z=-2.0 with fixed_atr across 0.5 to 1.5.
- cooldown_bars: no development-window effect; the same 7 baseline trades fired at 3, 6, 12, and 24 bars.
- atr_pause_multiple: no development-window effect across 1.5 to 3.0.

## Top development candidates
| Rank | Params | Final equity | Net PnL | Trades | Profit factor | Avg net trade | Same-bar exits | Notes |
|---|---|---:|---:|---:|---:|---:|---:|---|
| 1 | z=-1.25, adx=22, stop=1.0, tp=fixed_atr, fixed=1.25, cooldown=3, pause=2.0 | 2001.67 | 1.67 | 3 | inf | 0.56 | 0 | Exact post-fix backtest confirmed, but only 3 trades. |
| 2 | z=-1.25, adx=20, stop=1.0, tp=fixed_atr, fixed=1.0, cooldown=3, pause=2.0 | 2001.02 | 1.02 | 2 | inf | 0.51 | 0 | Exact post-fix backtest confirmed, but only 2 trades. |
| 3 | z=-1.75, adx=22, stop=2.5, tp=half_vwap, cooldown=3, pause=1.5 | 1999.22 | -0.78 | 10 | 0.72 | -0.08 | 0 | Best >=10-trade config; gross PnL 2.23 did not cover 3.01 fees. |

## Validation results
| Candidate | Final equity | Net PnL | Trades | Profit factor | Passed? | Reason |
|---|---:|---:|---:|---:|---|---|
| Rank 1 | n/a | n/a | 3 dev trades | n/a | No | Not promoted; failed trade_count >= 10 gate. |
| Rank 2 | n/a | n/a | 2 dev trades | n/a | No | Not promoted; failed trade_count >= 10 gate. |
| Rank 3 | n/a | n/a | 10 dev trades | 0.72 | No | Not promoted; negative net PnL and fees exceeded gross PnL. |

## Full-window results
| Candidate | Final equity | Net PnL | Trades | Profit factor | Passed? | Reason |
|---|---:|---:|---:|---:|---|---|
| None | n/a | n/a | n/a | n/a | No | No development candidate passed promotion, so full-window confirmation was not run. |

## Recommendation
- keep VWAP enabled: No; recommend disabling VWAP from default orchestration until entry quality improves.
- best config: None promoted. The best positive dev result was too sparse and clustered to trust.
- risks: fixed_atr positives depend on 2-3 March trades; >=10-trade configs remain fee-negative.
- next search space: revisit signal construction before more parameter tuning, especially fee-edge-aware entries, confirmation after z-score extremes, and regime-specific VWAP variants.

## Implementation note
- Fixed a backtest CLI wiring bug discovered during tuning: after `--asset-market crypto` reloads `config`, intraday strategy modules now refresh cached `INTRADAY` aliases so VWAP override flags actually affect the backtest.
