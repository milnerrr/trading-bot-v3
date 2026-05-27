# Experiment Tooling Plan — Cursor Brief

Target path on Mac: `/Users/milnerr/Projects/trading-bot-v3/docs/backtesting/EXPERIMENT_TOOLING_PLAN.md`

Status: plan only. No source files modified.

Grounding note: where signatures or call sites are confirmed from cached reads (`src/main.py:30 CONFIG_PATH`, runner argparse at lines 101-113, `WalkForwardEngine(data_provider, strategy_config, backtest_config)` call at runner line 154, `_validate_backtest_config` required_sections list, `WalkForwardEngine.__init__` grid load at `walk_forward.py:56`, `ParameterGrid` import surface in `src/backtest/__init__.py`, `parameter_surface.csv` column schema), they are referenced directly. Where the file body could not be read, the plan marks the spot `[verify]`. Cursor must confirm those line anchors before editing.

---

## Executive summary

Four tickets cover the experiment loop: a config-switchable launcher (ticket 1), a sweep-winner promoter (ticket 2), fixed_overrides locking in the sweep runner (ticket 3), and a paper-vs-backtest replay (ticket 4). Tickets 1-3 are tight, well-scoped, low-risk; ticket 4 is larger and lands in two stages. The dependency chain is 1 -> 3 -> 2 -> 4. Tickets 2 and 3 reuse `ParameterGrid.merge_with_base_config` rather than duplicating dotted-key merge logic; ticket 4 reuses the existing runner via subprocess. Nothing here changes strategy code; everything is tooling around the existing engine.

---

## Ticket 1: `src/main.py` accepts `--config` and `--run-name`

### Goal

Run `python -m src.main --config <path> [--run-name <name>] [--paper|--no-paper]` without editing files. Default behaviour unchanged when args omitted.

### Required changes

**File: `src/main.py`**

Confirmed line anchor: `CONFIG_PATH = Path("config/strategy_config.json")` at `src/main.py:30`. [Verify] the rest of the module: whether it currently has a `main()` function or runs at module level, where `paper_mode` is read from the config, and which logger is used.

Refactor module-level code into a `main(argv: list[str] | None = None) -> int` function. Keep the `if __name__ == "__main__":` block, but have it call `sys.exit(main())`.

Add an argument parser inside `main`:

```python
def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="src.main", description="Run the SPY trading bot")
    parser.add_argument(
        "--config",
        default="config/strategy_config.json",
        help="Path to strategy config JSON",
    )
    parser.add_argument(
        "--run-name",
        default=None,
        help="Run name appended to log lines and output file names",
    )
    paper_group = parser.add_mutually_exclusive_group()
    paper_group.add_argument(
        "--paper",
        dest="paper_override",
        action="store_const",
        const=True,
        default=None,
        help="Force paper mode regardless of config",
    )
    paper_group.add_argument(
        "--no-paper",
        dest="paper_override",
        action="store_const",
        const=False,
        help="Force live mode regardless of config",
    )
    return parser
```

In `main`, after parsing:

1. Resolve `args.config` to an absolute `Path` and load via the existing config-loading code.
2. If `args.paper_override is not None`, set `strategy_config["execution"]["paper_mode"] = args.paper_override` BEFORE constructing whichever component reads that flag. The `execution.paper_mode` key is confirmed in `config/strategy_config.json`.
3. If `args.run_name` is provided, plumb it into the root logger via a single format-string change at startup. Scope is intentionally bounded to root-level prefix only — see "Decisions taken" below.
4. Pass `run_name` through to any output-file naming. If no such output exists, this is a no-op.

Keep `CONFIG_PATH = Path("config/strategy_config.json")` as a module-level fallback constant only if other code imports it. If nothing imports it, remove it.

### Backward compatibility

`python -m src.main` (no args) must behave identically to today: same default config path, same paper-mode resolution from config, same log format minus the optional run-name prefix.

### Tests in `tests/test_main.py` (create file)

Isolate the arg-parsing and override-application into helper functions so tests don't need to stand up the full bot:

- `test_parse_args_defaults_config_path`
- `test_parse_args_custom_config_path`
- `test_parse_args_run_name_optional`
- `test_paper_flag_overrides_config_value` — config has `paper_mode: false`, args include `--paper`, assert override applied.
- `test_no_paper_flag_overrides_config_value` — symmetric.
- `test_paper_flag_absent_respects_config` — config has `paper_mode: true`, no flag, paper_mode stays true.
- `test_paper_and_no_paper_mutually_exclusive` — passing both raises SystemExit (argparse behaviour).
- `test_run_name_prefixes_log_output` — call `main(["--config", tmp_cfg, "--run-name", "candidate_test"])` with `caplog` at INFO level, assert at least one record contains `candidate_test`. Mock the bot construction so the test exits cleanly.

### Acceptance

- `python -m src.main` works as before.
- `python -m src.main --config config/strategy_config.candidate.json --run-name candidate_test` launches against a candidate config copy. Log lines contain `candidate_test`.
- `python -m src.main --paper` flips paper mode on even if the config disables it.
- All new tests pass under `PYTHONPATH=. pytest tests/test_main.py -v`. Full suite still green.

---

## Ticket 2: `scripts/promote_winning_config.py`

### Goal

Programmatically merge the top-ranked combo from a sweep run into the base strategy config, producing a candidate config ready for paper trading.

### Inputs

```
--run-dir <path>      required  output/backtests/<run_name>_<timestamp>/
--base-config <path>  default config/strategy_config.json
--output <path>       required  where to write the candidate JSON
--rank-by <metric>    default mean_train_sharpe
--min-trades <int>    default 20
--rank <int>          default 1
```

Valid `--rank-by` values (derived from confirmed `parameter_surface.csv` columns): `mean_train_score`, `mean_train_return`, `mean_train_sharpe`, `mean_train_max_drawdown`, `mean_train_profit_factor`, `mean_train_trade_count`. Reject anything else with a clear error.

### Behaviour

```python
def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    surface = _load_parameter_surface(Path(args.run_dir))   # raises if missing/empty
    combos = _aggregate_by_combo(surface)                    # group by param_hash
    eligible = combos[combos["mean_train_trade_count"] >= args.min_trades]
    if eligible.empty:
        print("No combos meet --min-trades filter", file=sys.stderr)
        return 1
    metric_col = _resolve_metric_column(args.rank_by, eligible)
    eligible = eligible.sort_values(metric_col, ascending=False).reset_index(drop=True)
    if args.rank > len(eligible):
        print(f"--rank {args.rank} > available combos {len(eligible)}", file=sys.stderr)
        return 1
    picked = eligible.iloc[args.rank - 1]
    params = json.loads(picked["params_json"])
    base = _load_json(args.base_config)
    candidate = ParameterGrid({}).merge_with_base_config(base, params)
    _write_json(args.output, candidate)
    _print_summary(picked, params, base, candidate, metric_col)
    return 0
```

Key implementation notes:

- Import `ParameterGrid` from `src.backtest.parameter_grid` and call `merge_with_base_config(base, params)`. From the cached read, this is an instance method (not staticmethod), so instantiate with empty grid `ParameterGrid({})` and call. Do not duplicate the dotted-key merge logic.
- Aggregation: `groupby("param_hash")` then `mean()` over numeric columns; carry `params_json` through by taking `first()`. The same `param_hash` always maps to the same `params_json`, so `first()` is safe.
- `_print_summary` prints to stdout: combo rank, rank metric value, mean trade count, the param dict picked, and a unified diff of changed keys using `difflib.unified_diff` on sorted JSON.
- Output JSON written with `indent=2`. Match the style of existing config files — do not sort keys if the existing convention preserves insertion order. [Verify what `config/strategy_config.json` uses.]
- Strip any `_train_*` private keys from `params_json` before merging — the cached `selected_params_by_fold.csv` shows entries like `_train_sharpe`, `_train_score` are embedded in the params dict and are not real strategy keys.

### Edge cases

- Missing `parameter_surface.csv` -> `FileNotFoundError` -> print clear message, exit 1.
- Empty surface -> exit 1.
- `--rank` larger than available combos -> exit 1 with the count.
- Bad `--rank-by` -> list valid options, exit 1.
- `params_json` keys not present in base config -> `ParameterGrid.merge_with_base_config` already creates missing parent keys via `setdefault`-style logic. Confirmed from cached read of `parameter_grid.py`. If verification shows otherwise, the merge must be patched as part of this ticket.
- Private `_train_*` keys in params -> filtered before merge.

### Tests in `tests/test_promote_winning_config.py` (create file)

- `test_picks_top_combo_by_default` — synthetic surface with three combos at distinct mean_train_sharpe; assert combo with max sharpe is picked.
- `test_rank_2_picks_second_combo` — same surface, `--rank 2`, assert second combo.
- `test_min_trades_filter_excludes_low_trade_combos` — surface includes a combo with mean trades 5; default `--min-trades 20` excludes it; assert it is not picked even if it has the best sharpe.
- `test_dotted_keys_applied_to_base_config` — picked combo has `noise_boundary.lookback_days: 11`; assert output JSON has `output["noise_boundary"]["lookback_days"] == 11` and other keys untouched.
- `test_missing_parent_keys_created` — picked combo has `signal_engine.new_param: 7`; base config has no `signal_engine` block; assert output has `signal_engine.new_param: 7` and other base keys intact.
- `test_private_train_keys_filtered_from_merge` — params_json contains `_train_sharpe`; assert it does NOT appear in output candidate.
- `test_missing_run_dir_errors_cleanly` — non-existent `--run-dir`; assert exit code 1 and a useful stderr message.
- `test_rank_out_of_range_errors_cleanly` — `--rank 999`; assert exit 1.
- `test_bad_rank_by_errors_cleanly` — `--rank-by mean_unicorn`; assert exit 1.

### Acceptance

Running against `output/backtests/coarse_sweep_v3_20260527_042909` with defaults produces a candidate config whose merged values come from the rank-1 combo by `mean_train_sharpe`. Print the picked combo so the user can verify by eye against `parameter_surface.csv` (top combo by `mean_sharpe` is lookback_days=11, target_daily_vol_pct=2.5, hard_stop_pct=0.75, max_vix_regime_entry=60, vix_elevated_size_multiplier=0.5).

---

## Ticket 3: `fixed_overrides` support in `WalkForwardEngine`

### Goal

Let sweep configs declare a `fixed_overrides: {dotted_key: scalar_value}` block that locks known-good params across every grid combo. Grid values win on collision.

### Required changes

**File: `src/backtest/walk_forward.py`**

Confirmed line anchor: `self.grid = ParameterGrid(backtest_config.get("parameter_grid", {}))` at `walk_forward.py:56`. [Verify] the surrounding lines: full `__init__` signature, where `self.base_strategy_config` is set, whether it deep-copies the input or holds a reference.

In `WalkForwardEngine.__init__`, after the strategy config is stored on `self` and before the grid is constructed, apply fixed_overrides:

```python
fixed_overrides = backtest_config.get("fixed_overrides", {}) or {}
if fixed_overrides:
    self.base_strategy_config = ParameterGrid({}).merge_with_base_config(
        self.base_strategy_config, fixed_overrides
    )
self.grid = ParameterGrid(backtest_config.get("parameter_grid", {}))
```

This produces a locked base. Every combo from `self.grid.combinations()` then merges on top via the existing per-combo merge in the fold loop, so grid keys override fixed keys when they collide.

Update the `WalkForwardEngine` class docstring with one paragraph:

```
fixed_overrides:
    Optional dict of dotted-key -> scalar overrides applied to the base
    strategy config before each combo is merged. Use this to lock known-
    good params across an entire sweep. Grid values override fixed values
    when keys collide. Empty or missing dict is a no-op.
```

**File: `scripts/run_walk_forward_backtest.py`**

Confirmed: `_validate_backtest_config` checks for required sections `["run", "data", "walk_forward", "parameter_grid", "execution_model", "risk_simulation", "outputs"]`. Do NOT add `fixed_overrides` to that list — it is optional.

Add a soft validation pass: if `fixed_overrides` is present, assert it is a dict and all values are scalars (int, float, str, bool, None). Reject lists with a clear message pointing to `parameter_grid` as the right home for sweep values.

```python
def _validate_fixed_overrides(config: dict[str, Any]) -> None:
    overrides = config.get("fixed_overrides")
    if overrides is None:
        return
    if not isinstance(overrides, dict):
        raise ValueError("fixed_overrides must be a dict")
    for key, value in overrides.items():
        if isinstance(value, (list, tuple, dict)):
            raise ValueError(
                f"fixed_overrides[{key!r}] must be a scalar; "
                f"use parameter_grid for sweep values"
            )
```

Call from the main flow next to `_validate_backtest_config(backtest_config)`. On failure, return `EXIT_CONFIG_VALIDATION`.

### Precedence

Documented order: `base_strategy_config` -> `fixed_overrides` (applied once in `__init__`) -> `grid combo` (applied per-combo). Last write wins. Falls out of the existing merge order, no separate precedence flag needed.

### Tests

**`tests/test_parameter_grid.py`** [Verify file exists. If not, create.]

- `test_fixed_overrides_applied_to_all_combos` — sweep grid `{"noise_boundary.lookback_days": [5, 7]}`, fixed_overrides `{"risk_manager.hard_stop_pct": 0.75}`. Build engine, iterate combos, assert each merged config has `hard_stop_pct == 0.75`.
- `test_fixed_overrides_can_be_overridden_by_grid_when_keys_collide` — grid `{"risk_manager.hard_stop_pct": [0.5, 1.0]}`, fixed_overrides `{"risk_manager.hard_stop_pct": 99.0}`. Assert merged configs see grid values 0.5 and 1.0, never 99.0.
- `test_missing_fixed_overrides_block_is_valid` — config has no `fixed_overrides` key; engine constructs without error; merged combos match the base config plus grid (regression).
- `test_fixed_overrides_empty_dict_is_valid` — `fixed_overrides: {}`; same as missing.
- `test_fixed_overrides_with_list_value_raises` — validation rejects list values.
- `test_fixed_overrides_with_non_dict_raises` — validation rejects strings, lists.

**`tests/test_walk_forward.py`** [Verify file exists.]

- `test_walk_forward_engine_applies_fixed_overrides_to_base_config` — instantiate `WalkForwardEngine` with a real backtest config containing `fixed_overrides`, assert `engine.base_strategy_config` reflects the overrides.

### Acceptance

- Existing `coarse_sweep_v3_*.json` config runs unchanged (no `fixed_overrides` key).
- A sweep config with `fixed_overrides: {"noise_boundary.lookback_days": 11, "position_sizing.target_daily_vol_pct": 2.5, "risk_manager.hard_stop_pct": 0.75, "risk_manager.max_vix_regime_entry": 60, "risk_manager.vix_elevated_size_multiplier": 0.5}` plus a `parameter_grid` over only signal_engine keys produces the same trades as the current `--strategy-config config/strategy_config.v3winners.json` workaround.
- All new tests pass; full suite stays green.

---

## Ticket 4: `scripts/paper_vs_backtest_replay.py`

### Goal

Weekly sanity check during paper trading. Replay the paper week's date range in backtest using the same config and compare trades side by side.

Lowest priority. Lands in two stages.

### Stage A — side-by-side dump (do first)

Inputs:

```
--paper-trades <path>        required  Alpaca paper trade CSV export
--strategy-config <path>     required
--start <YYYY-MM-DD>         required
--end <YYYY-MM-DD>           required
--output <path>              required  markdown report
```

Behaviour:

1. Shell out to `scripts/run_walk_forward_backtest.py` via `subprocess.run` with a temp backtest config. Rationale: the runner already encodes temp-config handling, output-dir naming, error codes, and validation. Reimplementing a single-window engine is more code than a 20-line subprocess wrapper.
2. Build the temp backtest config: extend start date backwards by 12 months to satisfy the walk-forward train window; only compare trades inside the user's specified `[start, end]` range. Empty `parameter_grid: {}` produces a single combo from the base strategy config. [Verify empty grid is accepted — if not, use a no-op single-element grid keyed on a base config value.]
3. Capture the runner's output directory from the new run, read its `trades.csv`, filter to the user window.
4. Parse paper trades from CSV. Expected columns: `timestamp, symbol, side, qty, price, order_type, status`. Filter to `status == "filled"`. Fail loudly if the column set does not match — do not try to be clever about schema variants.
5. Write a markdown report with two tables: paper trades and backtest trades, sorted by timestamp. No matching, no deltas at this stage.

### Stage B — trade matching and deltas (follow-up)

Add per-trade matching with a 5-minute tolerance on entry timestamps. Pair entries first, then exits keyed off matched entries. Compute deltas for entry_price (bps), exit_price (bps), qty, pnl_usd, holding_minutes, exit_reason. Aggregate metrics: matched count, unmatched counts, mean/median entry slippage, PnL totals, win rate paper vs backtest. Flag matched pairs where `|entry_price_delta_bps| > 25` or `|pnl_delta_usd| > 50`.

Report layout: summary at top, then sections for matched, unmatched_paper, unmatched_backtest.

### Tests in `tests/test_paper_vs_backtest_replay.py` (create file)

Stage A:

- `test_writes_report_with_paper_and_backtest_tables` — synthetic paper trades, mocked subprocess result, assert both tables present.
- `test_handles_empty_paper_trades_file` — header-only CSV; report still written, paper table empty.
- `test_errors_when_paper_trades_file_missing` — exit 1.
- `test_errors_when_paper_csv_schema_mismatches` — wrong column set; exit 1 with clear message.

Stage B:

- `test_matches_trades_by_timestamp` — paper at 10:00, backtest at 10:02, tolerance 5min, asserts match.
- `test_matches_trades_outside_tolerance_are_unmatched`
- `test_handles_unmatched_paper_trades`
- `test_handles_unmatched_backtest_trades`
- `test_computes_pnl_delta`
- `test_flags_suspicious_deltas`

### Acceptance

Stage A: synthetic paper CSV + minimal strategy config produces a markdown report with both tables. Real Alpaca paper CSV produces a sensible report when supplied.

Stage B: synthetic matched pairs produce expected deltas and counts; suspicious-delta flagging works.

### Note on prioritisation

Ship Stage A within ticket 4. Stage B lands later as a follow-up. Weekly sanity-check during paper trading needs only the side-by-side dump to spot gross divergences. Sophisticated matching matters once paper trading reveals something worth chasing.

---

## Cross-cutting risks

- **Test isolation.** Several new tests construct configs and instantiate engines. Make sure none write to the real `output/backtests/` tree; use `tmp_path` fixtures. Ticket 4 shells out to the runner — either pass `--run-name paper_replay_test` to a temp output dir or mock the subprocess entirely. Otherwise the test suite leaves artefacts.
- **`ParameterGrid.merge_with_base_config` semantics.** Tickets 2 and 3 both depend on this method. Cursor must verify in `parameter_grid.py`: (a) deep copy of the base, (b) dotted-key splitting on `.`, (c) `setdefault` on parents, (d) scalar leaf assignment. If any are missing, fix in `parameter_grid.py` as part of ticket 3 with a regression test.
- **Logging plumbing in ticket 1.** Scope intentionally bounded to a root-level format prefix. If nested loggers need the run name too, that is a follow-up ticket — do not let it expand the blast radius of this one.
- **Paper trade schema drift.** Alpaca's CSV export schema has changed before. Validate column names hard and fail loudly. Do not accept multiple schemas.
- **Backtest determinism under different runs.** Ticket 4 compares paper trades to a fresh backtest replay. Confirm by running the replay twice on the same data and checking trade-level identity before trusting any deltas.

---

## Order of operations

1. **Ticket 1 first.** Small, no dependencies, unblocks paper-trading workflow immediately. ~1 hour.
2. **Ticket 3 second.** Unlocks future sweep configs. Independent of ticket 2. ~2 hours including tests.
3. **Ticket 2 third.** Depends on ticket 3 conceptually (the `merge_with_base_config` audit happens in ticket 3 and ticket 2 reuses the verified implementation). ~1-2 hours.
4. **Ticket 4 last, Stage A only.** ~half a day. Stage B is a follow-up ticket.

Why this order: tickets 1 and 3 are the user's current bottleneck (can't easily swap configs or lock params); ticket 2 is a convenience once those exist; ticket 4 is monitoring for a paper-trade campaign that has not yet started.

---

## Decisions taken (no questions back)

1. **Run-name plumbing depth in ticket 1.** Root-level log prefix only. Grep-based filtering is enough for the current paper-trade workflow. If nested-logger plumbing or trade-journal filename injection becomes necessary, that is a follow-up ticket — out of scope here.
2. **Paper trade file format in ticket 4.** CSV with columns `timestamp, symbol, side, qty, price, order_type, status`, filtered to `status == "filled"`. If the actual Alpaca export uses different columns, the schema validator will fail loudly and the user supplies a sample to pin the parser. Do not attempt multi-schema support.
3. **`fixed_overrides` precedence with the current exit_gate_sweep workaround.** Re-enabling `fixed_overrides` in `exit_gate_sweep_config.json` after ticket 3 lands must produce the same combos as the current `--strategy-config config/strategy_config.v3winners.json` workaround. Document this as the regression check; if it diverges, the workaround was wrong (the user has not run the sweep yet, so no production artefacts depend on the old behaviour).

---

## End of plan
