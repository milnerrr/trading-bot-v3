# Donchian breakout sweep report

## Test status

- Full test suite: passed.
  - `ASSET_MARKET=crypto pytest --ignore=tests/test_backtest_opt.py -q`
  - Result: 273 passed, 1 skipped, 2 expected legacy deprecation warnings.
- Focused tests: passed.
  - `python -m pytest tests/test_donchian_breakout.py -v`
  - Result: 12 passed.
  - `python -m pytest tests/test_main_backtest_cli.py -v`
  - Result: 9 passed.
  - `python -m pytest tests/test_intraday_backtester.py -v`
  - Result: 10 passed.
- Implementation/plumbing issues found: none.

## Baseline development result

- Command:
  - `ASSET_MARKET=crypto python main.py --backtest --asset-market crypto --symbols BTC/USD --start 2026-02-18 --end 2026-05-18 --mode validation --strategy donchian_breakout --signal-timeframe 5m --commission-pct 0.0025 --fast-regime-only --compare`
- Output directory:
  - `backtest_logs/20260521_231215_BTC_USD`
- final_equity: 1986.08
- net_pnl: -13.92
- gross_pnl: -8.26
- fees: 5.66
- fee_drag_ratio: 0.69
- trades: 20
- net_win_rate: 25%
- profit_factor: 0.0
- average_net_trade: -0.70
- max_drawdown: 0.77%
- stop_count: 13
- take_profit_count: 5
- time_stop_count: 1
- trailing_stop_count: 0
- same_bar_exits: 6
- rejected_signals: 66
- fee_edge_rejections: 53
- position_size_rejections: 0

## Filter attribution

- bars_checked: 14,348
- regime_pass: 1,825
- channel_ready: 1,825
- breakout_pass: 237
- trend_filter_pass: 237
- atr_expansion_pass: 223
- volume_pass: 139
- confirmation_pass: 139
- tp_distance_pass: 139
- fee_edge_pass: 86
- signal_emitted: 86
- risk_approved: 53
- executed: 20
- cooldown_blocked: 18
- existing_position_blocked: 15
- stopped_out: 14
- take_profit_hit: 5
- time_stop_hit: 1
- trailing_stop_hit: 0
- biggest bottleneck: FastRegime filter first, then breakout and volume filters. Fee edge rejected 53 of 139 otherwise confirmed candidates.

## One-factor sweep findings

- lookback_bars:
  - Tested `24`.
  - Output directory: `backtest_logs/20260521_232144_BTC_USD`
  - Result: final_equity 1988.87, net_pnl -11.13, gross_pnl -5.46, trades 20, same_bar_exits 7.
  - Finding: Slightly less negative than baseline, but still fails net PnL, gross PnL, fee drag, and same-bar gates.
- channel_mode:
  - Not run.
  - Reason: exact CLI runs took about 8.6-8.8 minutes each, and earlier probes already failed development gates.
- confirmation_mode:
  - Tested `next_bar_hold`.
  - Output directory: `backtest_logs/20260521_233036_BTC_USD`
  - Result: final_equity 1988.69, net_pnl -11.31, gross_pnl -5.34, trades 20, same_bar_exits 4.
  - Finding: Reduced same-bar exits from 6 to 4, but still fails net PnL, gross PnL, and same-bar gates.
- atr_tp_multiple:
  - Tested `1.5`.
  - Output directory: `backtest_logs/20260521_233943_BTC_USD`
  - Result: final_equity 1985.59, net_pnl -14.41, gross_pnl -8.75, trades 20, same_bar_exits 7.
  - Finding: Worse than baseline and rejected.
- atr_stop_multiple:
  - Not run.
  - Reason: no tested development candidate came close to promotion gates.
- volume_multiple:
  - Not run.
  - Reason: no tested development candidate came close to promotion gates.
- atr_expansion_min:
  - Not run.
  - Reason: no tested development candidate came close to promotion gates.
- atr_expansion_max:
  - Not run.
  - Reason: no tested development candidate came close to promotion gates.
- max_hold_bars:
  - Not run.
  - Reason: no tested development candidate came close to promotion gates.

## Exit-mode findings

- atr_tp:
  - Baseline exit mode tested and rejected.
- trailing_atr:
  - Not run.
  - Reason: baseline and targeted probes failed development gates.
- donchian_mid_exit:
  - Not run.
  - Reason: baseline and targeted probes failed development gates.

## Top development candidates

| Rank | Params | Fee | Final equity | Net PnL | Trades | PF | Avg net trade | Same-bar exits | Classification | Notes |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| 1 | `lookback_bars=24` | 0.0025 | 1988.87 | -11.13 | 20 | 0.0 | -0.56 | 7 | Rejected | Best net PnL among tested configs, but negative before and after fees. |
| 2 | `confirmation_mode=next_bar_hold` | 0.0025 | 1988.69 | -11.31 | 20 | 0.0 | -0.57 | 4 | Rejected | Fewer same-bar exits, still above gate and negative gross/net PnL. |
| 3 | baseline | 0.0025 | 1986.08 | -13.92 | 20 | 0.0 | -0.70 | 6 | Rejected | Enough trades, but negative expectancy and same-bar gate failure. |
| 4 | `atr_tp_multiple=1.5` | 0.0025 | 1985.59 | -14.41 | 20 | 0.0 | -0.72 | 7 | Rejected | Closer TP increased fee-edge rejections and worsened outcome. |

## Fee sensitivity

Fee sensitivity was not run. All tested development candidates had negative gross PnL, so lower commission tiers cannot make them viable; they are rejected rather than scale-only viable.

| Candidate | Fee | Final equity | Net PnL | Trades | Fees | Fee drag | Classification |
|---|---:|---:|---:|---:|---:|---:|---|
| baseline | 0.0025 | 1986.08 | -13.92 | 20 | 5.66 | 0.69 | Rejected |
| `lookback_bars=24` | 0.0025 | 1988.87 | -11.13 | 20 | 5.68 | 1.04 | Rejected |
| `confirmation_mode=next_bar_hold` | 0.0025 | 1988.69 | -11.31 | 20 | 5.97 | 1.12 | Rejected |
| `atr_tp_multiple=1.5` | 0.0025 | 1985.59 | -14.41 | 20 | 5.66 | 0.65 | Rejected |

## Validation results

Validation was not run. No development-window candidate met the required promotion gates.

| Candidate | Fee | Final equity | Net PnL | Trades | PF | Passed? | Reason |
|---|---:|---:|---:|---:|---:|---|---|
| None | - | - | - | - | - | No | No development config passed promotion gates. |

## Full-window results

Full-window confirmation was not run. No candidate passed development and validation gates.

| Candidate | Fee | Final equity | Net PnL | Trades | PF | Passed? | Reason |
|---|---:|---:|---:|---:|---:|---|---|
| None | - | - | - | - | - | No | No validation candidate existed. |

## Recommendation

- promote: no
- tier 1 viable: no
- scale-only viable: no
- best config: none; `lookback_bars=24` was least negative but still rejected.
- should it become default orchestrated strategy: no
- risks:
  - All tested configs had negative gross and net PnL.
  - Same-bar exits remained above the `<= 1` gate.
  - Profit factor was 0.0 across tested runs.
  - Fee drag was material and sometimes exceeded gross PnL magnitude.
  - Exact CLI sweeps are expensive in this environment because each live-parity run still trains walk-forward HMM states for metadata, even with cached bars.
- next search space:
  - Keep Donchian experimental.
  - Consider redesigning exits to avoid conservative same-bar stop-outs before further sweeping.
  - Consider adding a faster deterministic sweep harness that reuses precomputed regime states and cached bars before running large grids.
  - Move to the next candidate family if the goal is immediate promotion.

## Fast harness rerun

After adding the fast intraday sweep harness, the earlier sweep set was rerun with cached BTC/USD 5m bars, precomputed FastRegime, precomputed Donchian indicators, `fast_regime_only=true`, and `commission_pct=0.0025`.

### One-factor and exit sweep rerun

- Output directory: `data/tuning/donchian_fast_sweep_rerun_001`
- Configs tested: 47
- Runtime: 117.40 seconds
- HMM skipped: true
- Classifications:
  - `rejected_negative`: 47
- Positive net PnL configs: 0
- Positive gross PnL configs: 0
- Configs with same-bar exits <= 1: 0
- Best net/gross config:
  - Params: `donchian_exit_mode=trailing_atr`, `donchian_enable_trailing_atr=true`, `donchian_trailing_atr_multiple=1.0`
  - final_equity: 1993.32
  - net_pnl: -6.68
  - gross_pnl: -0.99
  - trades: 20
  - profit_factor: 0.47
  - same_bar_exits: 7
  - classification: `rejected_negative`

### Combined grid rerun

- Output directory: `data/tuning/donchian_fast_sweep_combined_001`
- Configs tested: 81
- Runtime: 201.69 seconds
- HMM skipped: true
- Grid:
  - `donchian_lookback_bars`: 36, 48, 72
  - `donchian_atr_tp_multiple`: 2.0, 2.5, 3.0
  - `donchian_atr_stop_multiple`: 1.25, 1.5, 2.0
  - `donchian_volume_multiple`: 0.75, 1.0, 1.25
- Classifications:
  - `rejected_negative`: 81
- Positive net PnL configs: 0
- Positive gross PnL configs: 0
- Configs with same-bar exits <= 1: 0
- Best net/gross config:
  - Params: `donchian_lookback_bars=72`, `donchian_atr_tp_multiple=3.0`, `donchian_atr_stop_multiple=1.25`, `donchian_volume_multiple=1.25`
  - final_equity: 1989.78
  - net_pnl: -10.22
  - gross_pnl: -4.39
  - trades: 20
  - profit_factor: 0.24
  - same_bar_exits: 7
  - classification: `rejected_negative`

### Fast rerun conclusion

- No fast-sweep candidate qualified for exact slow validation.
- Fee sensitivity was not rerun because every tested fast-sweep config was negative before fees.
- Donchian remains experimental and should not be promoted or enabled by default.
