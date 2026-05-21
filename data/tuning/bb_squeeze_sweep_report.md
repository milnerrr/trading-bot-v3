# BB-Keltner squeeze sweep report

## Test status
- full test suite: `ASSET_MARKET=crypto python -m pytest --ignore=tests/test_backtest_opt.py -q` passed, 255 passed / 1 skipped / 2 deprecation warnings.
- focused tests: `python -m pytest tests/test_bb_keltner_squeeze.py -v tests/test_main_backtest_cli.py -v tests/test_intraday_backtester.py -v` passed, 25 passed.
- implementation/plumbing issues found: BB boolean sweep flags needed explicit `true` / `false` value support; fixed and covered by CLI tests.

## Baseline dev result
- final_equity: 2000.00
- net_pnl: 0.00
- trades: 0
- gross_pnl: 0.00
- fees: 0.00
- net_win_rate: 0.00
- profit_factor: 0.00
- same_bar_exits: 0

## Filter attribution
- bars_checked: 14348
- regime_pass: 1825
- squeeze_on_seen: 708
- squeeze_release_pass: 25
- close_above_upper_bb_pass: 3
- rsi_pass: 3
- volume_pass: 0
- tp_distance_pass: 0
- fee_edge_pass: 0
- executed: 0
- biggest bottleneck: release + close-above-upper-BB produced only 3 RSI-passing bars, and none cleared the baseline volume filter.

## One-factor sweep findings
- atr_tp_multiple: 1.5 / 2.0 / 2.5 / 3.0 all produced 0 trades.
- atr_stop_multiple: 1.0 / 1.25 / 1.5 / 2.0 all produced 0 trades.
- volume_multiple: 1.25 / 1.5 / 2.0 / 2.5 all produced 0 trades.
- rsi_min: 45 / 50 / 55 / 60 all produced 0 trades.
- kc_atr_multiple: 1.75 and 2.0 reached 1-2 volume passes, but 0 signals because the fee-edge gate did not pass.
- max_hold_bars: 24 / 48 / 72 / 96 all produced 0 trades.

## Optional confirmation/trailing findings
- close_above_prior_high: skipped; no development candidate passed entry and promotion gates.
- middle_slope_positive: skipped; no development candidate passed entry and promotion gates.
- price_above_vwap: skipped; no development candidate passed entry and promotion gates.
- trailing_atr: skipped; only targeted combined runs emitted trades, and each had 1 same-bar stop loss.

## Top development candidates
| Rank | Params | Final equity | Net PnL | Trades | PF | Avg net trade | Same-bar exits | Notes |
|---|---|---:|---:|---:|---:|---:|---:|---|
| 1 | `kc_atr_multiple=1.75, atr_tp_multiple=2.5` | 1999.36 | -0.64 | 1 | 0.00 | -0.64 | 1 | Fails profitability, trade-count, and same-bar gates. |
| 2 | `kc_atr_multiple=1.75, atr_tp_multiple=3.0` | 1999.36 | -0.64 | 1 | 0.00 | -0.64 | 1 | Fails profitability, trade-count, and same-bar gates. |
| 3 | `kc_atr_multiple=2.0, atr_tp_multiple=2.5` | 1999.36 | -0.64 | 1 | 0.00 | -0.64 | 1 | Fails profitability, trade-count, and same-bar gates. |
| 4 | `kc_atr_multiple=2.0, atr_tp_multiple=3.0` | 1999.36 | -0.64 | 1 | 0.00 | -0.64 | 1 | Fails profitability, trade-count, and same-bar gates. |

## Validation results
| Candidate | Final equity | Net PnL | Trades | PF | Passed? | Reason |
|---|---:|---:|---:|---:|---|---|
| None | n/a | n/a | n/a | n/a | No | No development-window candidate met minimum gates. |

## Full-window results
| Candidate | Final equity | Net PnL | Trades | PF | Passed? | Reason |
|---|---:|---:|---:|---:|---|---|
| None | n/a | n/a | n/a | n/a | No | Validation was not run because no development candidate advanced. |

## Recommendation
- keep BB enabled: yes, behind explicit `--strategy bb_squeeze` / `--enabled-strategies bb_squeeze` only.
- best config: none promoted.
- should it become default orchestrated strategy: no.
- risks: current entry is too sparse, and the only combined trades relied on same-bar stop outcomes.
- next search space: redesign entry diagnostics around release bars, volume definition, and same-bar entry timing before larger sweeps.
