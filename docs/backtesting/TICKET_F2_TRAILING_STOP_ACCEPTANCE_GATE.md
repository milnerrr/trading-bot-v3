# Ticket F2 — Ship trailing-stop activation fix and retire smoke-fold acceptance gate

## Context

Ticket F added profit-gated activation to the backtest trailing stop using `trailing_stop.min_profit_activation_pct`, defaulting to `0.3` when omitted.

The implementation confirmed:

- Backtest trailing stops previously activated immediately on entry fill.
- Trail magnitude is currently `avg_daily_return * 100` percent, sourced from `boundaries["avg_daily_return"]`.
- Long stop anchors ratchet with `max(anchor, bar_high)`.
- Short stop anchors ratchet with `min(anchor, bar_low)`.
- Profit-gated activation now waits until the position has moved favourably by the configured threshold.

The smoke fold produced only 4 trailing-stop fires:

- 1 winner.
- 1 effectively breakeven exit.
- 2 losers that armed in profit, then fully reversed.

That gives a 25% win rate, but the sample is too small to treat as a valid acceptance signal. Raising the threshold to 0.31% produced zero fires, which would overfit to one quarter.

Decision: ship the Ticket F logic unchanged and validate trailing-stop behaviour at sweep level.

## Files to update

No logic changes are required.

Update documentation only, preferably in whichever document currently records the trailing-stop acceptance criterion:

- `docs/backtesting/HARD_STOP_AND_UNREALIZED_PNL_PLAN.md`
- or a newer relevant backtesting / paper-spec implementation note if that is now the source of truth

## Required documentation change

Replace the single-fold acceptance gate:

```text
trailing_stop wins >50% of fires
```

with a sweep-level validation gate:

```text
Trailing-stop validation is performed across the full v4 sweep, not on a single smoke fold.
Target: trailing_stop win rate >45% aggregate and positive aggregate trailing_stop PnL.
Single-fold win rates are not valid acceptance signals when fire count is low.
```

## Confirm config state

Confirm these remain true:

- `trailing_stop.min_profit_activation_pct` exists in `config/strategy_config.json`.
- The default in code is `0.3` if omitted.
- Backtest trailing stops activate only after favourable move from entry reaches the configured threshold.
- Ratchet behaviour remains unchanged before and after activation.

## Sweep plumbing check

Confirm `trailing_stop.min_profit_activation_pct` can be overridden by the existing parameter-grid / config-merge path.

Do not add it to the v4 sweep grid yet. We only need to know it is sweepable later if v4 shows trailing-stop behaviour still needs tuning.

Possible future targeted sweep values:

```json
"trailing_stop.min_profit_activation_pct": [0.2, 0.3, 0.5]
```

## Verification commands

Run the existing focused tests:

```bash
python -m pytest tests/test_backtest_order_manager.py tests/test_backtest_executor.py -q
```

Expected result: 19 passing tests, or higher if additional tests have been added.

No further smoke run is required for F2 alone.

## Acceptance criteria

- No trailing-stop logic changes are made.
- Documentation no longer requires >50% trailing-stop win rate on a single smoke fold.
- Documentation defers trailing-stop validation to the full v4 sweep.
- Tests pass.
- `trailing_stop.min_profit_activation_pct` remains config-driven and later sweepable.

## Report back

Return:

- Test result summary.
- Name of the documentation file updated.
- Confirmation that no logic changes were made.
- Confirmation that `trailing_stop.min_profit_activation_pct` can be overridden through existing config / parameter-grid plumbing.
