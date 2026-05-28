# Hard Stop and Unrealised PnL Wiring — Implementation Plan

Target path on Mac: `/Users/milnerr/Projects/trading-bot-v3/docs/backtesting/HARD_STOP_AND_UNREALIZED_PNL_PLAN.md`

Status: plan only. No source files have been modified by this document. Cursor is expected to implement against the live tree.

Note on grounding: `src/risk/risk_manager.py` (179 lines) has been read in full and all method names, fields and signatures referenced from that file are exact. For the other files (executor.py, backtest_executor.py, event_replay.py, backtest_order_manager.py, backtest_broker.py, order_manager.py, alpaca_client.py) the symbol names below reflect the conventions visible in this repo and the user's prior assessment, but Cursor must verify exact line anchors before editing. Where a signature or call site is unconfirmed, the plan flags it with "[verify]".

---

## 1. Executive summary

`risk_manager.hard_stop_pct` is dead config: present in the schema and the sweep grid but never read by any runtime path. We wire it as a separate intraday gate owned by `RiskManager`, checked on every bar against the registered entry price, independent of the boundary/VWAP/trailing exits driven by `avg_daily_return`. Separately, the daily-loss gate (`max_daily_loss_pct`) is upgraded from realised-only to realised+unrealised so it acts as a continuous kill switch rather than a pre-entry check. Both gates use the existing `emergency_halt` -> `order_manager.close_all_positions()` path for force-flattening, keeping a single halt mechanism. The same code paths execute identically in live (`src/execution/executor.py`) and backtest (`src/backtest/backtest_executor.py` driven by `src/backtest/event_replay.py`) so parity holds.

---

## 1.1 Known parity divergence (resolved)

Historical divergence: live submitted broker trailing-stop orders after entry fills, while backtest did not simulate trailing-stop triggers and therefore could only exit via software checks.

Resolution: backtest now models trailing-stop triggers explicitly and applies deterministic per-bar ordering:

1. Hard-stop risk gate
2. Trailing-stop trigger processing
3. Signal-engine exits (`vwap_take_profit`, `boundary_exit`)

This keeps first-trigger-wins behavior reproducible in walk-forward runs and smoke folds.

---

## 2. Design decisions

### 2.1 Where the hard stop check lives

**Decision.** `RiskManager` owns the check. Add `check_hard_stop(current_price: float) -> tuple[bool, str]`. Both `Executor` (live) and `BacktestExecutor` call it on every bar while a position is open.

**Alternative considered.** Push the check into the executor bar-loop directly, alongside the existing boundary/VWAP exit evaluation in `signal_engine` or the executor.

**Why we picked the RiskManager.** Three reasons. First, the existing `RiskManager` already centralises gate logic (`check_order`, `_daily_loss_breached`, `emergency_halt`) and owns `session_pnl_usd` / `is_halted`. Putting the hard stop next to those keeps the surface coherent. Second, this makes the gate unit-testable without standing up an executor or a broker stub — the existing `tests/test_risk_manager.py` pattern extends naturally. Third, parity: the executor in live and backtest both already hold a reference to `RiskManager`, so the call site is identical in both paths.

### 2.2 How entry price and side flow into RiskManager

**Decision.** Add `register_entry(symbol: str, side: str, entry_price: float, qty: int) -> None` and `clear_entry(symbol: str) -> None` on `RiskManager`. The live executor calls `register_entry` immediately after the entry fill is confirmed (post-order-manager `submit_order` success [verify call site in `src/execution/executor.py`]); the backtest executor calls it from the same place in its fill path [verify in `src/backtest/backtest_executor.py`]. Both call `clear_entry` on exit fill, in the same place where they currently call `risk_manager.update_pnl(realised_pnl_usd)`.

**Alternative considered.** Pull position state from `alpaca_client.get_positions()` on every bar. Rejected because (a) the backtest path uses `BacktestBroker` which mimics this surface but adds latency on every bar call, and (b) we already have to track per-trade entry price for hard-stop reference anyway, so duplicating it in `RiskManager` is cheap.

**New RiskManager state fields.**
```
self.current_position_symbol: str | None = None
self.current_position_side: str | None = None        # "long" or "short"
self.current_position_entry_price: float | None = None
self.current_position_qty: int = 0
self.current_unrealized_pnl_usd: float = 0.0
```
All five are initialised to None/0 in `__init__` and reset in `initialise_session` and `clear_entry`.

### 2.3 Unrealised PnL feeding into the daily-loss gate

**Decision.** Add `update_unrealized(current_price: float) -> None` on `RiskManager`. It computes `current_unrealized_pnl_usd` from the registered entry price, side, and qty. The combined gate uses `session_pnl_usd + current_unrealized_pnl_usd` inside `_daily_loss_breached`. The executor calls `update_unrealized` on every bar while a position is open, before `check_hard_stop` and before evaluating signals.

**Alternative considered.** A new config flag like `daily_loss_includes_unrealized: true`. Rejected per the user's brief — the upgrade is unconditional; there is no good reason to keep the realised-only behaviour.

**Signature on the breach helper.**
```python
def _daily_loss_breached(self, risk_cfg: dict[str, Any]) -> bool:
    combined = self.session_pnl_usd + self.current_unrealized_pnl_usd
    pct_limit = self._daily_loss_limit_usd(risk_cfg)
    absolute_limit = risk_cfg.get("max_daily_loss_absolute_usd")
    if combined < -abs(pct_limit):
        return True
    if absolute_limit is not None and combined < -abs(float(absolute_limit)):
        return True
    return False
```

### 2.4 Force-flatten path

**Decision.** Both gates use the existing `emergency_halt(reason, ...)` path, which already calls `self.order_manager.close_all_positions()` and sets `self.is_halted = True`. Add two new reason codes: `"hard_stop"` (does NOT halt the session — only closes the current trade) and `"daily_loss_intraday"` (halts the session, same effect as the existing `"daily_loss"`).

**Important divergence between the two gates.** Hard stop fires per-trade and must allow the session to continue (so the bot can take the next setup). Daily-loss intraday is a session-level kill switch. We therefore split the close path:

- `check_hard_stop` calls a new `_force_close_position(reason: str) -> None` method which invokes `self.order_manager.close_all_positions()` but does NOT set `is_halted`. It does call `clear_entry` after the close path returns.
- Daily-loss intraday calls the existing `emergency_halt("daily_loss_intraday", ...)` which both closes positions and sets `is_halted = True`.

**`BacktestOrderManager.close_all_positions` confirmation.** [Verify] the live `OrderManager.close_all_positions` exists and is what the existing `emergency_halt` already calls. The backtest counterpart `BacktestOrderManager` must expose the same method name with matching semantics. If it does not, add it: it should iterate `BacktestBroker.get_positions()` and submit a market exit for each at the current bar's reference price (see 2.6 for fill model).

### 2.5 Ordering of checks on each bar

**Decision.** On every bar, while a position is open, the executor calls in this order:

1. `risk_manager.update_unrealized(current_price)` — refresh the combined PnL.
2. `breached, reason = risk_manager.check_hard_stop(current_price)` — per-trade gate. If breached, force-close that one position and skip signal evaluation for this bar.
3. `breached, reason = risk_manager.check_daily_loss_intraday()` — session-level gate. If breached, force-close and halt the session.
4. Only if both gates pass: evaluate the boundary/VWAP/signal logic as today.

**Why this ordering.** Hard stop is a per-trade fast-exit and should win precedence over the daily-loss check, because if the hard stop fires it converts unrealised loss into realised loss and the daily-loss check will see the new realised number on the next bar. Putting daily-loss first would occasionally double-fire (close on hard stop boundary, then also halt the session) when the user only intended one trade to stop out. With hard stop first, daily-loss only halts when the cumulative loss across multiple trades crosses the cap.

### 2.6 Slippage and fill model for forced exits

**Decision in backtest.** Use the same `slippage_bps` and side-aware sign that the existing exit path uses [verify in `src/backtest/backtest_executor.py` and `src/backtest/backtest_broker.py`]. Fill model differs by gate:

- **Hard stop fill.** Fill at the stop trigger price, i.e. `entry_price * (1 - hard_stop_pct/100)` for longs and `entry_price * (1 + hard_stop_pct/100)` for shorts, with slippage applied on the unfavourable side. This is more realistic than filling at next-bar open, because a real stop order would fill near the trigger. See 6 for the bar-low/bar-high reasoning.
- **Daily-loss intraday fill.** Fill at the current bar's close (or next bar open if the executor's existing convention is next-bar — [verify]), with slippage. This matches the existing emergency-halt behaviour for a market close.

**Decision in live.** No change required. The live executor submits a market close via `order_manager.close_all_positions()`; broker fills at the prevailing price. The hard-stop check is a software trigger — we do not place a resting stop order at the broker. (A future iteration could; out of scope here.)

---

## 3. File-by-file change list

### 3.1 `src/risk/risk_manager.py`

Add fields in `__init__`:
```python
self.current_position_symbol: str | None = None
self.current_position_side: str | None = None
self.current_position_entry_price: float | None = None
self.current_position_qty: int = 0
self.current_unrealized_pnl_usd: float = 0.0
```

Extend `initialise_session` to reset all five.

Add methods:
```python
def register_entry(self, symbol: str, side: str, entry_price: float, qty: int) -> None: ...
def clear_entry(self, symbol: str) -> None: ...
def update_unrealized(self, current_price: float) -> None: ...
def check_hard_stop(self, current_price: float) -> tuple[bool, str]: ...
def check_daily_loss_intraday(self) -> tuple[bool, str]: ...
def _force_close_position(self, reason: str) -> None: ...
```

- `update_unrealized` computes:
  - long: `qty * (current_price - entry_price)`
  - short: `qty * (entry_price - current_price)`
  - sets `self.current_unrealized_pnl_usd`. Early-return zero if `current_position_entry_price is None`.

- `check_hard_stop` reads `risk_cfg.get("hard_stop_pct")`. If `None` or no open position, returns `(False, "")`. Otherwise computes the trigger:
  - long breach if `current_price <= entry_price * (1 - pct/100)`
  - short breach if `current_price >= entry_price * (1 + pct/100)`
  - on breach: calls `_force_close_position("hard_stop")` and returns `(True, "hard_stop")`. The executor should treat the return value as authoritative and not also try to close.

- `check_daily_loss_intraday` calls `_daily_loss_breached(risk_cfg)`. On breach it calls `emergency_halt("daily_loss_intraday", limit_usd=...)` and returns `(True, "daily_loss_intraday")`.

- `_force_close_position` calls `self.order_manager.close_all_positions()` inside a try/except mirroring `emergency_halt`'s except clause. After the close attempt it calls `self.clear_entry(self.current_position_symbol)` so subsequent bars see no position.

Modify `_daily_loss_breached` per 2.3 to use the combined value.

Modify `update_pnl(realised_pnl_usd)` to also call `clear_entry` IF the executor's exit path doesn't already do it explicitly. Cleaner option: leave `update_pnl` alone and require the executors to call `clear_entry` adjacent to `update_pnl`. Pick the explicit option to keep `RiskManager` agnostic of who called it.

Extend `emergency_halt` to accept the new reason code `"daily_loss_intraday"`. The notification path can route to the same `notifier.daily_loss_halt(...)` already used for `"daily_loss"`, since the user-facing event is the same.

### 3.2 `src/execution/executor.py` (live)

Locate the entry-fill path. Immediately after the entry order returns a confirmed fill [verify the variable name — likely `fill_price`, `qty`, `side`], add:
```python
self.risk_manager.register_entry(symbol, side, fill_price, qty)
```

Locate the exit-fill path. Where the executor currently computes `realised_pnl_usd` and calls `self.risk_manager.update_pnl(realised_pnl_usd)`, add immediately after:
```python
self.risk_manager.clear_entry(symbol)
```

Locate the per-bar loop (the method that receives a new bar event in live, often `on_bar` or `process_bar` [verify]). At the top of the bar handler, before signal evaluation, add:
```python
if self.risk_manager.current_position_entry_price is not None:
    self.risk_manager.update_unrealized(current_price)
    hard_stopped, _ = self.risk_manager.check_hard_stop(current_price)
    if hard_stopped:
        return  # position closed by RiskManager; nothing more to do this bar
    daily_loss_tripped, _ = self.risk_manager.check_daily_loss_intraday()
    if daily_loss_tripped:
        return  # session halted by RiskManager
```

`current_price` here should be whatever the live executor already uses as the latest reference price (likely the last trade or current bar close [verify]). Use bar close in live; in backtest we use a more conservative intrabar price (see 3.4).

### 3.3 `src/broker/order_manager.py` and `src/broker/alpaca_client.py`

[Verify] that `OrderManager.close_all_positions()` already exists and is what the current `RiskManager.emergency_halt` calls. The existing call site in `risk_manager.py` is `self.order_manager.close_all_positions()` so the method must exist. No changes expected here.

If `register_entry` ever needs to read the actual filled side and qty from the broker, the wrapper already exposes `alpaca_client.get_positions()`. We do not call that on the hot path — we trust the value passed into `register_entry` from the executor's fill handler.

### 3.4 `src/backtest/backtest_executor.py`

Mirror the live executor changes:

- After the simulated entry fill, call `self.risk_manager.register_entry(symbol, side, fill_price, qty)`.
- After the simulated exit fill, call `self.risk_manager.clear_entry(symbol)` adjacent to the existing `self.risk_manager.update_pnl(realised_pnl_usd)`.
- In the per-bar loop, before signal evaluation, add the same five-line block from 3.2 but using `worst_case_price` (computed in `event_replay`, see 3.5) for the hard-stop check and current bar close for `update_unrealized` and the daily-loss check.

Two prices for two checks:
- `update_unrealized` uses the bar close so the running PnL is realistic and stable.
- `check_hard_stop` uses the worst-case intrabar price (low for long, high for short) so the stop fires when intrabar movement would have triggered it.

[Verify the existing bar object exposes `low` and `high`.] Per the user's brief and turn 5 notes, `event_replay` uses a `namedtuple` Bar. If that namedtuple is `(open, high, low, close, volume, timestamp)` or similar, use those fields directly.

### 3.5 `src/backtest/event_replay.py`

Provide the worst-case price to the executor's bar handler. Two options:

- **Option A (preferred).** Add a helper `worst_case_price_for_side(bar, side) -> float` returning `bar.low` if `side == "long"` else `bar.high` if `side == "short"`. Call sites in `backtest_executor.py` use this when invoking `check_hard_stop`.
- **Option B.** Make the `BacktestExecutor` reach into the bar tuple itself. Faster path but couples the executor to bar internals.

Pick A. `event_replay` already owns the bar object.

No further changes to `event_replay`'s replay loop — the call ordering is determined by `BacktestExecutor.on_bar` [verify exact name], which we modify in 3.4.

### 3.6 `src/backtest/backtest_order_manager.py`

[Verify] `BacktestOrderManager.close_all_positions()` exists. If it does, no changes. If it does not, add it:

```python
def close_all_positions(self) -> None:
    for position in self.broker.get_positions():
        side = "sell" if position.side == "long" else "buy"
        self.submit_order(
            symbol=position.symbol,
            qty=position.qty,
            side=side,
            is_exit=True,
            reference_price=self._current_reference_price,  # whatever field the executor sets
        )
```

The exact signature must match the existing `submit_order` in this file [verify].

### 3.7 `src/backtest/backtest_broker.py`

Likely no changes. If `BacktestOrderManager.close_all_positions` is being added new in 3.6, ensure `BacktestBroker` already supports the market-exit path it depends on. The existing exit path used by normal boundary/VWAP exits is the model to follow.

### 3.8 Configuration plumbing

No changes to `src/main.py`, `src/utils/*`, or any config loader. `hard_stop_pct` already exists in `coarse_sweep_config.json` and individual strategy configs; the change is purely runtime wiring.

---

## 4. Configuration schema notes

- `risk_manager.hard_stop_pct` stays where it is. Values are percent (e.g. 0.5 means 0.5%). The existing sweep grid `[0.5, 0.75, 1.0, 1.5, 2.0]` is correct.
- `risk_manager.hard_stop_pct: null` (or key absent) disables the hard-stop gate. `check_hard_stop` returns `(False, "")` in that case. This preserves backward compatibility with any config that does not yet set the key.
- `risk_manager.max_daily_loss_pct` semantics change unconditionally: it now applies to realised + unrealised. No new flag, no opt-out. This is the documented behaviour change.
- `risk_manager.max_daily_loss_absolute_usd` if set continues to work the same way and now also applies to the combined PnL.

---

## 5. Test plan

All new tests live in the existing `tests/` directory. Run with `PYTHONPATH=. pytest tests/ -v`. Must keep the suite at 78+ pass.

### 5.1 New tests in `tests/test_risk_manager.py`

- `test_register_entry_records_position_state` — asserts the five new fields are populated correctly.
- `test_clear_entry_resets_position_state` — asserts the five fields return to None/0.
- `test_update_unrealized_long_positive_when_price_above_entry` — long, price > entry, unrealised > 0.
- `test_update_unrealized_long_negative_when_price_below_entry` — long, price < entry, unrealised < 0.
- `test_update_unrealized_short_positive_when_price_below_entry` — short, price < entry, unrealised > 0.
- `test_hard_stop_long_triggers_when_price_below_entry_minus_pct` — long entry at 500, `hard_stop_pct=1.0`, price 494.99 -> `(True, "hard_stop")`.
- `test_hard_stop_short_triggers_when_price_above_entry_plus_pct` — short entry at 500, `hard_stop_pct=1.0`, price 505.01 -> `(True, "hard_stop")`.
- `test_hard_stop_not_triggered_within_band` — long entry at 500, `hard_stop_pct=1.0`, price 495.5 -> `(False, "")`.
- `test_hard_stop_disabled_when_pct_is_none` — config has no `hard_stop_pct`, returns `(False, "")` even at huge adverse moves.
- `test_hard_stop_disabled_when_no_open_position` — returns `(False, "")` when `register_entry` has not been called.
- `test_hard_stop_calls_close_all_positions` — uses a mock `order_manager`, asserts `close_all_positions` was called exactly once and `clear_entry` was applied (state fields cleared).
- `test_hard_stop_does_not_set_is_halted` — verifies the per-trade gate does not flip the session-level kill switch.
- `test_unrealized_pnl_included_in_daily_loss_check` — `session_pnl_usd=0`, `current_unrealized_pnl_usd=-X` where X exceeds the cap, `check_daily_loss_intraday` returns `(True, "daily_loss_intraday")`.
- `test_unrealized_pnl_breach_force_flattens` — mock `order_manager`, assert `close_all_positions` called and `is_halted` true.
- `test_realized_pnl_only_still_works_after_exit` — closes a position with `clear_entry`, sets `session_pnl_usd=-X`, asserts daily-loss still breaches with no open position.
- `test_check_order_still_blocks_when_realized_only_breach` — regression on the existing pre-entry gate.

### 5.2 New tests in `tests/test_backtest_executor.py`

- `test_backtest_executor_calls_register_entry_on_fill` — asserts after a simulated entry fill, the executor calls `risk_manager.register_entry` with the correct args.
- `test_backtest_executor_calls_clear_entry_on_exit` — exits a trade, asserts `clear_entry` called.
- `test_backtest_executor_calls_hard_stop_on_every_bar` — open a position, feed multiple bars, assert `check_hard_stop` is invoked for each bar while position open.
- `test_backtest_executor_force_flattens_on_hard_stop_breach` — construct a bar whose low crosses the trigger, assert position closed at the trigger price (or trigger * slippage) and no signal evaluated.
- `test_backtest_executor_hard_stop_uses_bar_low_for_long` — long with bar close above trigger but bar low below trigger, asserts the stop fires.
- `test_backtest_executor_force_flattens_on_intraday_daily_loss` — construct a sequence where unrealised loss crosses the cap intrabar, assert position closed and session halted before the next entry signal can fire.
- `test_backtest_executor_skips_signal_when_halted` — once `is_halted` is true, no new entries even if a signal would fire.

### 5.3 New tests in `tests/test_backtest_order_manager.py`

- Only required if `close_all_positions` is being added. If so:
  - `test_close_all_positions_submits_exit_for_each_open_position`
  - `test_close_all_positions_handles_empty_position_list`

### 5.4 Parity test extension in `tests/test_parity_checker.py`

- `test_parity_live_vs_backtest_hard_stop` — construct identical bar sequences for live (mocked broker) and backtest, fire a hard stop in both, assert the resulting exit price, realised PnL, and final session state match within the existing parity tolerance.

### 5.5 No expected regressions

The existing 78 tests should pass unchanged because:

- The `check_order` API is unchanged.
- `update_pnl` is unchanged.
- `_daily_loss_breached` now also reads `current_unrealized_pnl_usd`, which defaults to 0.0 — so any test that does not register an entry sees the same behaviour as before.
- The new methods are additions, not replacements.

If any existing test reaches into `RiskManager.__init__` with positional args that we now reorder, that's the only fragile point. Keep the new fields at the end of `__init__` and do not change the signature of `__init__`.

---

## 6. Backtest engine considerations

The hard-stop check in backtest must reflect intrabar movement, not just the bar close. If we only used `bar.close`, a long entry at 500 with `hard_stop_pct=1.0` would not fire on a bar whose close was 495.50 but whose low was 493.80 — yet a real stop would have triggered at 495.00 and filled near there.

**Worst-case intrabar price.** For long positions, use `bar.low`. For short positions, use `bar.high`. Pass this into `check_hard_stop` from the executor's bar handler via the helper added in 3.5.

**Fill price on hard-stop trigger.** Fill at the trigger price, not at the bar low or bar high. The trigger price is `entry_price * (1 - pct/100)` for longs and `entry_price * (1 + pct/100)` for shorts. Apply `slippage_bps` on the unfavourable side: for a long exit at trigger, fill `trigger * (1 - slippage_bps/10000)`; for a short exit at trigger, fill `trigger * (1 + slippage_bps/10000)`.

**Why not next-bar open.** The existing boundary/VWAP exit path likely fills at next-bar open to model order arrival latency. That is reasonable for signal-driven exits but unrealistic for stops, which behave as resting orders at the broker (in the conceptual model — see 2.6 — even though we are simulating them in software). Filling at next-bar open would systematically overstate stop losses on gap days and understate them on V-shaped intrabar moves. Filling at the trigger with slippage is the closest honest approximation.

**Gap-down handling.** If `bar.open` for a long position is already below the trigger (overnight gap or the very first bar after entry gapping through the stop), fill at `min(bar.open, trigger) * (1 - slippage_bps/10000)`. Mirror for shorts with `max(bar.open, trigger)`. This is the only place a fill can land below the trigger; document it in the docstring of the fill helper.

**Daily-loss intraday fill.** Use the existing exit-fill convention (next-bar open with slippage) because it is a market close, not a stop. This matches the existing `emergency_halt` behaviour on the realised-PnL path.

---

## 7. Migration and rollout steps

1. Implement the `RiskManager` changes from 3.1 and add all unit tests in 5.1. Run `PYTHONPATH=. pytest tests/test_risk_manager.py -v`. All new tests pass; existing tests in this file still pass.
2. Wire `BacktestExecutor` (3.4) and any required `BacktestOrderManager` additions (3.6). Add tests from 5.2 and 5.3. Smaller blast radius than live, easier to verify. Run `PYTHONPATH=. pytest tests/test_backtest_executor.py tests/test_backtest_order_manager.py -v`.
3. Add the `event_replay` worst-case helper (3.5) and wire it into `BacktestExecutor`. Re-run the backtest test files.
4. Wire the live `Executor` (3.2). No new live-specific tests beyond what exists, since live is exercised via the parity test in 5.4.
5. Add and run `test_parity_live_vs_backtest_hard_stop` from 5.4.
6. Run the full suite: `PYTHONPATH=. pytest tests/ -v`. Must show 78 + new tests, all passing.
7. Run `scripts/run_walk_forward_backtest.py` with `--run-name smoke_one_fold` on a single fold using the existing smoke config. Confirm trades.csv shows exit reasons including `hard_stop` rows.
8. Re-run the coarse sweep on the trimmed grid (drop `max_daily_loss_pct` from the sweep since it is already wired; keep `hard_stop_pct`). Grid:
   ```
   noise_boundary.lookback_days:              [5, 7, 9, 11]
   position_sizing.target_daily_vol_pct:      [1.5, 2.0, 2.5]
   risk_manager.hard_stop_pct:                [0.5, 0.75, 1.0, 1.5]
   risk_manager.vix_elevated_size_multiplier: [0.5, 1.0]
   risk_manager.max_vix_regime_entry:         [40, 60]
   ```
9. Run `scripts/analyse_sweep.py` against the new run. Confirm `hard_stop_pct` now shows non-zero variance across mean train Sharpe.

---

## 8. Acceptance criteria

The change is done when all of the following hold:

- [ ] `PYTHONPATH=. pytest tests/ -v` reports >= 78 + N passes (N = number of new tests added), zero failures, zero errors.
- [ ] All new tests listed in section 5 exist and pass.
- [ ] In a single-fold smoke backtest with `hard_stop_pct=0.5`, the `trades.csv` output contains at least one row with exit reason `hard_stop`.
- [ ] In the same date range, a smoke backtest with `hard_stop_pct=0.5` produces strictly more exits than the same config with `hard_stop_pct=2.0`. (If both are zero, the gate is not wired correctly.)
- [ ] `analyse_sweep.py` over the post-wiring coarse sweep shows non-zero variance in mean train Sharpe across `hard_stop_pct` values. (The "all values identical" entry from the prior analysis must be gone.)
- [ ] On a constructed bar sequence where unrealised PnL crosses the daily-loss cap before any exit, the daily-loss halt fires intraday and `close_all_positions` is invoked. Verifiable via the new test in 5.2.
- [ ] Parity test `test_parity_live_vs_backtest_hard_stop` passes within existing tolerance.
- [ ] No changes to any config schema files; only to runtime Python and tests.

---

## 9. Risks and gotchas

- **Double-counting PnL on the same bar as an exit.** If the boundary/VWAP exit closes the position on bar N and the daily-loss check runs after the exit on the same bar, the realised PnL is already in `session_pnl_usd` and `current_unrealized_pnl_usd` should be zero (because `clear_entry` was called). Cursor must ensure `clear_entry` runs adjacent to `update_pnl` on every exit path, not in a delayed handler. The test `test_realized_pnl_only_still_works_after_exit` covers this.
- **Hard stop and a regular exit firing on the same bar.** Hard stop check runs first per section 2.5, so if both would fire on the same bar, hard stop wins. The exit reason in `trades.csv` reads `hard_stop`, not the boundary/VWAP reason.
- **Sign conventions for shorts.** Make sure `register_entry(side="short")` is consistent with however the executor reports side. If the executor uses `"sell"` for short entries, normalise to `"short"` inside `register_entry`. Pick one canonical form and document it in the docstring of `register_entry`.
- **Two halt mechanisms.** The existing realised-PnL `_daily_loss_breached` is called inside `check_order` before new entries and invokes `emergency_halt("daily_loss", ...)`. The new intraday gate calls `emergency_halt("daily_loss_intraday", ...)`. Both ultimately call `close_all_positions` and set `is_halted = True`. Confirm there is no path where both fire on the same bar — the intraday check runs first in the bar loop, so by the time `check_order` is called for the next entry the session is already halted and `check_order` short-circuits on `self.is_halted`. Acceptable.
- **`flat_before_close_minutes` interaction.** [Verify] this config governs an end-of-session forced flatten. If it is implemented in the executor's bar loop, it should run AFTER the hard-stop and daily-loss checks; flattening for time-of-day should not race against a hard-stop trigger on the same bar. Most likely it already runs after the signal block, so the ordering already holds — but worth a sanity check during implementation.
- **`hard_stop_pct` of 0 or negative.** Treat <=0 the same as `None` (disabled). Add a guard in `check_hard_stop`.
- **Backtest fills outside the bar's price range.** If `hard_stop_pct` is wider than the bar's adverse range, the trigger is never hit and we never fill. Correct behaviour. The `bar.low <= trigger` (for longs) check naturally handles this.
- **Walk-forward determinism.** The forced-flatten path adds new exits, which slightly changes `session_pnl_usd` trajectories and therefore the next-bar daily-loss state. As long as the same bar input deterministically produces the same execution, walk-forward replay remains deterministic. The new code adds no randomness.
- **`session_start_equity` zero on first session.** `_daily_loss_limit_usd` multiplies `session_start_equity` by `max_daily_loss_pct/100`. If `initialise_session` has not been called (or returns 0), the cap is zero and the new combined gate would fire on any tiny adverse tick. Confirm `initialise_session` is called before the first bar in both live and backtest paths; if not, guard `check_daily_loss_intraday` to return `(False, "")` when `session_start_equity <= 0`.

---

## 10. Decisions taken (no questions back)

1. **Hard-stop fill price.** Fill at the trigger price with slippage on the unfavourable side, plus the gap-down clause in section 6. Not next-bar open.
2. **Position state granularity.** Singleton (one open position at a time) consistent with `max_open_positions=1`. If multi-position is ever needed, refactor `register_entry`/`clear_entry` to symbol-keyed dicts at that point.

---

## End of plan
