# Intraday crypto architecture

## Signal pipeline

```text
1m/5m BTC bars → FastRegime (5m, 3-bar persistence) → strategy selection
  → Signal → RiskManager → BrokerOrderExecutor → BrokerPositionManager
```

Daily HMM remains a **second opinion** (size throttle / veto), not the primary strategy switcher.

## v1 strategies

| ID | Role |
|----|------|
| `vwap_mr` | Mean reversion to rolling 24h VWAP |
| `ema_momentum` | EMA 9/21 cross with ADX trend filter |

`VolatileTransition` → **no trade** in v1. BB squeeze, grid, and OFI are later phases.

## Signal contract

Required fields: `symbol`, `direction`, `entry_price`, `stop_loss`, `take_profit`, `position_size_pct`, `confidence`, `strategy_name`, `reasoning`, `metadata`.

Required metadata keys:

- `intraday_strategy_id`, `fast_regime`, `hmm_state`, `timeframe`
- `expected_edge_pct`, `estimated_round_trip_fee_pct`, `cooldown_bars_after_stop`

## Risk / fees

- `RiskManager` is final authority on size (`position_size_pct` from strategies is advisory).
- Fee gate: `expected_edge_pct >= estimated_round_trip_fee_pct × min_expected_edge_vs_fees` (default 1.5×).
- Alpaca taker baseline: 0.25% per side → 0.5% round trip → **0.75%** minimum edge at 1.5×.

## Backtest CLI

```bash
ASSET_MARKET=crypto python main.py --backtest \
  --symbols BTC/USD --start 2024-01-01 --end 2024-06-01 \
  --asset-market crypto --mode validation \
  --strategy orchestrated --commission-pct 0.0025
```

Flags:

- `--strategy orchestrated|vwap_mr|ema_momentum|all`
- `--fast-regime-only` — disable HMM overlay
- `--signal-timeframe 1m|5m`

Discrete engine rules: no look-ahead; entries fill after `fill_delay_bars`; conservative stop-before-TP on ambiguous bars; daily HMM from last **closed** daily bar strictly before bar `t`.

## Known limitations

- Grid and OFI are not validated in v1.
- OFI requires live order book; bar-proxy is smoke-test only.
- Parameter optimisation should wait until baseline behaviour is sane.

## Roadmap

1. BB-Keltner squeeze (`core/intraday_strategies/bb_squeeze.py` stub)
2. Grid execution system (`grid.py` stub)
3. OFI live-paper (`ofi.py` stub)
