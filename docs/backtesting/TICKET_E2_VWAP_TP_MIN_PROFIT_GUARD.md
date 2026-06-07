# Ticket E2 — Add minimum-profit guard to VWAP take-profit

## Context

Ticket E fixed the directional logic in `vwap_take_profit`:

- Longs now fire on `price >= session_vwap` while in profit.
- Shorts now fire on `price <= session_vwap` while in profit.

That logic is directionally correct, but it overcorrected the behaviour. On the Q1 2025 smoke fold it fired on 110 of 126 trades (87.3%), profit factor collapsed to 0.51, and Sharpe collapsed to -3.14.

The exit is now firing the instant price drifts back to VWAP, booking micro-wins and stripping the `eod_flat` winners that currently carry the strategy's edge.

We need a minimum favourable-move threshold before VWAP take-profit becomes eligible.

## Files to update

- `config/strategy_config.json`
- `config/strategy_config.v3winners.json`
- `config/strategy_config.preexitsweep.bak`
- `src/strategy/signal_engine.py`
- `tests/test_signal_engine.py`

## Required config change

Add this under `signal_engine` in all relevant strategy config files:

```json
"vwap_tp_min_profit_pct": 0.15
```

## Required logic change

In `src/strategy/signal_engine.py`, gate `vwap_take_profit` on a minimum favourable move measured against the filled entry price.

Use the same entry-price basis already used by the existing in-profit check, i.e. `position.avg_entry_price` / filled `entry_price`, effectively post-slippage.

Long VWAP take-profit should be eligible only when:

```python
current_price >= session_vwap and ((current_price - entry_price) / entry_price * 100) >= vwap_tp_min_profit_pct
```

Short VWAP take-profit should be eligible only when:

```python
current_price <= session_vwap and ((entry_price - current_price) / entry_price * 100) >= vwap_tp_min_profit_pct
```

If `vwap_tp_min_profit_pct` is omitted from config, default to `0.15` in code.

Do not apply `confirmation_bars` or `min_holding_minutes` to `vwap_take_profit`. Those gates remain for the `boundary_exit` path only.

## Tests to add

Update `tests/test_signal_engine.py` with explicit coverage for:

- Long: price at or through VWAP but below minimum-profit threshold -> no `vwap_take_profit`.
- Long: price at or through VWAP and at or above threshold -> emits `vwap_take_profit`.
- Short: price at or through VWAP but below minimum-profit threshold -> no `vwap_take_profit`.
- Short: price at or through VWAP and at or above threshold -> emits `vwap_take_profit`.
- Config omits `vwap_tp_min_profit_pct` -> defaults to `0.15`.

## Verification commands

Run unit tests:

```bash
python -m pytest tests/test_signal_engine.py -q
```

Run the smoke fold:

```bash
python scripts/run_walk_forward_backtest.py \
  --strategy-config config/strategy_config.json \
  --backtest-config docs/backtesting/configs/smoke_one_fold.json \
  --fold-limit 1 \
  --run-name smoke_vwap_tp_minprofit_audit
```

## Acceptance criteria

The smoke fold should show:

- `vwap_take_profit` fire rate between 15% and 35% of trades.
- `vwap_take_profit` win rate greater than 65%.
- Average PnL per `vwap_take_profit` trade materially above the current $0.22.
- `eod_flat` still handles roughly 40% to 50% of trades.
- `eod_flat` retains a 60%+ win rate.
- Total trade count returns near the pre-fix 48-trade range, not the post-fix 126-trade churn profile.
- OOS aggregate beats the pre-fix smoke baseline of +1.14% return and Sharpe 1.02.

## Report back

Return these files or summaries for review before running the full v4 sweep:

- `aggregate_metrics.json`
- `fold_metrics.csv`
- `trades.csv`
- Exit-reason breakdown: count, win rate, total PnL, average PnL.
- Side breakdown: LONG vs SHORT count, win rate, total PnL.
