# EMA momentum tuning agent brief

## Role

You are the EMA momentum tuning agent for the intraday crypto trading bot.

Your job is to increase EMA momentum trade frequency without destroying positive expectancy after fees. You are not allowed to change global risk assumptions, commission assumptions, broker constraints, or unrelated strategy code.

## Repository

```bash
cd /workspace
source venv/bin/activate
```

Run all commands from the repository root.

## Current context

The current EMA momentum strategy is mechanically valid and positive after fees, but it produced too few trades to validate.

Latest known EMA result after changing `fractional_min_qty` to `0.0001`:

```text
strategy: ema_momentum
final equity: 2002.40
net PnL: +2.40
trades: 5
gross PnL: +3.91
fees: -1.51
net win rate: 80%
```

This is promising, but 5 trades across the full test period is not enough. The objective is to increase sample size while keeping net expectancy positive.

## Hard constraints

Do not change:

```text
commission_pct = 0.0025
asset_market = crypto
symbol = BTC/USD
signal_timeframe = 5m
fast_regime_only = true during tuning
global RiskManager settings
broker fee assumptions
fractional_min_qty
```

Do not add HMM overlay during this tuning phase.

Do not tune on the full period first.

Do not optimise only for final equity.

Do not accept a config that relies on same-bar exits.

## Windows

Use these windows.

### Development window

Use this for parameter search:

```text
2026-02-18 to 2026-05-18
```

### Validation window

Use this only after selecting top development candidates:

```text
2025-11-18 to 2026-02-17
```

### Full confirmation window

Use this only for candidates that pass validation:

```text
2024-01-01 to 2026-05-18
```

## Baseline command

Run this first and record the result.

```bash
ASSET_MARKET=crypto python main.py --backtest \
  --asset-market crypto \
  --symbols BTC/USD \
  --start 2026-02-18 \
  --end 2026-05-18 \
  --mode validation \
  --strategy ema_momentum \
  --signal-timeframe 5m \
  --commission-pct 0.0025 \
  --fast-regime-only \
  --compare
```

## Search space

Stay inside these bounds unless you can justify a change in the final report.

```yaml
adx_min:
  - 15
  - 18
  - 20
  - 22
  - 25
  - 30

volume_multiple:
  - 1.0
  - 1.1
  - 1.25
  - 1.5

atr_tp_multiple:
  - 0.75
  - 1.0
  - 1.25
  - 1.5
  - 2.0

atr_stop_multiple:
  - 0.75
  - 1.0
  - 1.25
  - 1.5

cooldown_bars:
  - 0
  - 3
  - 6
  - 12

allow_bear_bounce:
  - true
  - false
```

## Tuning process

### Round 1: filter attribution review

Before tuning, inspect `strategy_filter_attribution.csv` and `run_metadata.json`.

Answer:

```text
How many EMA cross candidates occurred?
Which filter removes the most candidates?
Is ADX the bottleneck?
Is volume the bottleneck?
Is fee/TP distance the bottleneck?
Are BearTrend trades helping or hurting?
```

### Round 2: one-factor sweeps

Start with one-factor sweeps against the current baseline. Do not run a huge grid first.

#### ADX minimum sweep

```bash
for A in 15 18 20 22 25 30; do
  ASSET_MARKET=crypto python main.py --backtest \
    --asset-market crypto \
    --symbols BTC/USD \
    --start 2026-02-18 \
    --end 2026-05-18 \
    --mode validation \
    --strategy ema_momentum \
    --signal-timeframe 5m \
    --commission-pct 0.0025 \
    --fast-regime-only \
    --ema-adx-min "$A" \
    --compare
done
```

#### Volume multiple sweep

```bash
for V in 1.0 1.1 1.25 1.5; do
  ASSET_MARKET=crypto python main.py --backtest \
    --asset-market crypto \
    --symbols BTC/USD \
    --start 2026-02-18 \
    --end 2026-05-18 \
    --mode validation \
    --strategy ema_momentum \
    --signal-timeframe 5m \
    --commission-pct 0.0025 \
    --fast-regime-only \
    --ema-volume-multiple "$V" \
    --compare
done
```

#### TP multiple sweep

```bash
for T in 0.75 1.0 1.25 1.5 2.0; do
  ASSET_MARKET=crypto python main.py --backtest \
    --asset-market crypto \
    --symbols BTC/USD \
    --start 2026-02-18 \
    --end 2026-05-18 \
    --mode validation \
    --strategy ema_momentum \
    --signal-timeframe 5m \
    --commission-pct 0.0025 \
    --fast-regime-only \
    --ema-atr-tp-multiple "$T" \
    --compare
done
```

#### Stop multiple sweep

```bash
for S in 0.75 1.0 1.25 1.5; do
  ASSET_MARKET=crypto python main.py --backtest \
    --asset-market crypto \
    --symbols BTC/USD \
    --start 2026-02-18 \
    --end 2026-05-18 \
    --mode validation \
    --strategy ema_momentum \
    --signal-timeframe 5m \
    --commission-pct 0.0025 \
    --fast-regime-only \
    --ema-atr-stop-multiple "$S" \
    --compare
done
```

#### Cooldown sweep

```bash
for C in 0 3 6 12; do
  ASSET_MARKET=crypto python main.py --backtest \
    --asset-market crypto \
    --symbols BTC/USD \
    --start 2026-02-18 \
    --end 2026-05-18 \
    --mode validation \
    --strategy ema_momentum \
    --signal-timeframe 5m \
    --commission-pct 0.0025 \
    --fast-regime-only \
    --ema-cooldown-bars "$C" \
    --compare
done
```

#### Bear bounce toggle

```bash
for B in true false; do
  ASSET_MARKET=crypto python main.py --backtest \
    --asset-market crypto \
    --symbols BTC/USD \
    --start 2026-02-18 \
    --end 2026-05-18 \
    --mode validation \
    --strategy ema_momentum \
    --signal-timeframe 5m \
    --commission-pct 0.0025 \
    --fast-regime-only \
    --ema-allow-bear-bounce "$B" \
    --compare
done
```

### Round 3: small combined sweep

Use results from Round 2 to select 2 to 3 promising values per parameter. Then run a small combined sweep.

Example starting combined sweep:

```bash
for A in 18 20 22; do
  for V in 1.0 1.1 1.25; do
    for T in 1.0 1.25 1.5; do
      for S in 0.75 1.0 1.25; do
        ASSET_MARKET=crypto python main.py --backtest \
          --asset-market crypto \
          --symbols BTC/USD \
          --start 2026-02-18 \
          --end 2026-05-18 \
          --mode validation \
          --strategy ema_momentum \
          --signal-timeframe 5m \
          --commission-pct 0.0025 \
          --fast-regime-only \
          --ema-adx-min "$A" \
          --ema-volume-multiple "$V" \
          --ema-atr-tp-multiple "$T" \
          --ema-atr-stop-multiple "$S" \
          --compare
      done
    done
  done
done
```

Only run this after one-factor sweeps identify useful bounds.

## Candidate promotion rules

Promote an EMA config from development to validation only if it meets most of these:

```text
net_pnl > 0
trade_count >= 8 over 90 days, or clear improvement over baseline frequency
average_net_trade > 0
profit_factor > 1.2
same_bar_exits <= 1
fees do not exceed gross PnL
take_profit exits are net positive as a group
BearTrend and BullTrend contribution are not both fragile
```

Because EMA is currently sparse, trade count is important. A config with only 1 or 2 profitable trades should not be considered strong.

## Validation command

For each top candidate, run the untouched validation window.

Replace the example parameter values with the candidate values.

```bash
ASSET_MARKET=crypto python main.py --backtest \
  --asset-market crypto \
  --symbols BTC/USD \
  --start 2025-11-18 \
  --end 2026-02-17 \
  --mode validation \
  --strategy ema_momentum \
  --signal-timeframe 5m \
  --commission-pct 0.0025 \
  --fast-regime-only \
  --ema-adx-min 20 \
  --ema-volume-multiple 1.1 \
  --ema-atr-tp-multiple 1.25 \
  --ema-atr-stop-multiple 1.0 \
  --compare
```

## Full-window confirmation command

Only run this for candidates that pass the validation window.

```bash
ASSET_MARKET=crypto python main.py --backtest \
  --asset-market crypto \
  --symbols BTC/USD \
  --start 2024-01-01 \
  --end 2026-05-18 \
  --mode validation \
  --strategy ema_momentum \
  --signal-timeframe 5m \
  --commission-pct 0.0025 \
  --fast-regime-only \
  --ema-adx-min 20 \
  --ema-volume-multiple 1.1 \
  --ema-atr-tp-multiple 1.25 \
  --ema-atr-stop-multiple 1.0 \
  --compare
```

## What to inspect after each run

Inspect these files in the latest `backtest_logs/*_BTC_USD` folder:

```text
run_metadata.json
benchmark_comparison.csv
trade_log.csv
risk_rejection_log.csv
strategy_filter_attribution.csv
```

Capture:

```text
final_equity
net_pnl
gross_pnl
fees
trade_count
net_win_rate
profit_factor
average_net_trade
stop_count
take_profit_count
same_bar_exits
rejected_signals
fee_edge_rejections
position_size_rejections
strategy_filter_attribution
BullTrend contribution
BearTrend contribution
```

## Final report format

Return a concise Markdown report with:

```markdown
# EMA momentum tuning report

## Baseline
- final_equity:
- net_pnl:
- trades:
- gross_pnl:
- fees:
- net_win_rate:
- main limitation:

## Filter attribution
- ema_cross_pass:
- ema50_pass:
- volume_pass:
- macd_pass:
- adx_pass:
- tp_distance_pass:
- fee_edge_pass:
- signal_emitted:
- executed:
- biggest bottleneck:

## One-factor sweep findings
- adx_min:
- volume_multiple:
- atr_tp_multiple:
- atr_stop_multiple:
- cooldown_bars:
- allow_bear_bounce:

## Top development candidates
| Rank | Params | Final equity | Net PnL | Trades | Profit factor | Avg net trade | Same-bar exits | Notes |
|---|---|---:|---:|---:|---:|---:|---:|---|

## Validation results
| Candidate | Final equity | Net PnL | Trades | Profit factor | Passed? | Reason |
|---|---:|---:|---:|---:|---|---|

## Full-window results
| Candidate | Final equity | Net PnL | Trades | Profit factor | Passed? | Reason |
|---|---:|---:|---:|---:|---|---|

## Recommendation
- keep EMA enabled:
- best config:
- risks:
- next search space:
```

This can be given back to the user. 

## Success condition

Success is not “get one profitable run”.

Success is:

```text
Increase EMA trade count while preserving positive net expectancy after fees, then confirm the result on an untouched validation window.
```

If EMA cannot increase frequency without losing expectancy, recommend keeping it as a low-frequency regime strategy and do not over-loosen filters.