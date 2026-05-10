# AI Trading Bot — Project Brief
> Hand this document to Perplexity Computer or Claude Code at the start of every session with: *"Read `trading-bot-brief-claude-updated.md` fully before we start. This is the full project context."*

---

## Current repo status (May 2026)

**Entry point:** `main.py` defines **`TradingSystem`**, which wires Alpaca, **`MarketDataClient`** (`data/market_data.py`), HMM, strategy, risk, execution, and monitoring. **Live trading is event-driven:** `MarketDataClient` runs **`StockDataStream`** subscriptions for **5-minute bars** and **quotes** on `config.WATCHLIST`; bar callbacks push into a **`queue.Queue`**, and `TradingSystem.run()` blocks on that queue (with a short timeout for feed-health checks). There is **no APScheduler-driven live loop** in `main.py`.

**HMM:** `hmm_engine.py` — BIC-selected **Gaussian HMM**, persisted as **`data/models/volatility_hmm.pkl`**, with online updates from features built in `data/feature_engineering.py`. **Startup** retrains if the file is missing or older than 7 days; **`_maybe_weekly_retrain`** in the bar loop retrains when at least 7 days have passed since the last training **in that process** (after any train, `last_retrain_at` is set).

**Strategy:** `core/regime_strategies.py` — **`StrategyOrchestrator`**, regime-based allocation signals, **`Signal`** dataclass.

**Risk:** `risk_manager.py` — **`RiskManager.validate_signal`**, **`CircuitBreaker`** (daily / weekly / peak drawdown tiers), correlation and limits per **`config.RISK`**.

**Execution:** `broker/order_executor.py` — **`submit_order`** (limit-first entry, optional market retry after timeout), **`submit_bracket_order`**, **`modify_stop`**; trailing stops in **`main._update_trailing_stops`** (ATR multiple varies by regime label).

**Positions:** `broker/position_manager.py` — **`BrokerPositionManager`**, startup sync, **`TradingStream`** trade updates. Root **`position_manager.py`** retains **EOD / cron–era** helpers for tests and legacy use; **live `main.py` does not schedule 15:30 / 15:45-style EOD jobs.**

**Monitoring:** `monitoring/logger.py` (**`MonitoringLogger`**), `monitoring/notifier.py` (**`EventNotifier`** — optional `MONITORING_WEBHOOK_URL`, email/SMTP env vars), `monitoring/dashboard.py` → **`data/monitoring/dashboard_state.json`**; optional **`monitoring/streamlit_app.py`**.

**CLI:** `--dry-run`, `--train-only`, `--backtest` (with `--compare` / `--stress-test` forwarded into the backtest argv), `--dashboard`.

**State:** **`state_snapshot.json`** at repo root (shutdown / error paths).

Legacy **FinBERT / sentiment / confluence signal stack** and the old backtester live under **`archive/legacy_pre_regime/`** — **archived reference only**, not the production path.

Treat **`config.py`** and **`.env.example`** / **`.env`** as source of truth for parameters. The sections below expand the same architecture without repeating the old scaffold narrative.

---

## Project overview

- Trades **US equities** via **Alpaca** (paper first; live when validated).
- **Regime-first**: **Training** fits on **daily** bars (first watchlist symbol); **live** features each bar come from rolling **5-minute** history via `data/feature_engineering.py`, updating **`RegimeState`** online.
- **Risk**: exposure caps, correlation-aware sizing, daily/weekly/peak drawdown tiers, max concurrent positions, duplicate-signal window, etc. (see `config.RISK`).
- **Monitoring**: structured **`MonitoringLogger`**, optional **`EventNotifier`** (webhook/email env vars), Discord via **`notifier.Notifier`**, and a **Rich/Streamlit-shaped dashboard** driven by `data/monitoring/dashboard_state.json`.

**Not in the live `main.py` path:** FinBERT / Claude sentiment, legacy signal confluence engine, or the old root **`position_manager.py`** APScheduler + EOD cron flow (that file remains for tests/legacy; runtime uses **`broker/position_manager.py`**).

---

## Account structure

**Broker policy** (margin vs cash, day-trade counts, buying power) is **your** responsibility. The bot does **not** implement FINRA pattern-day-trader limits; it uses **`config.RISK`** and the trade journal’s `is_day_trade` flag for bookkeeping only.

**Operational note:** The current runtime does **not** schedule a mandatory **end-of-session flat** like the legacy bot. Positions are **DAY** orders where applicable; plan **manual or external scheduling** if you require flat-at-close.

---

## Environment setup (Mac)

### Step 1: Prerequisites
```bash
python3 --version   # 3.11+ recommended

# pyenv optional
brew install pyenv
pyenv install 3.11.9
pyenv global 3.11.9
```

### Step 2: Project layout (repository root)
```
trading-bot-v3/
├── main.py                    # TradingSystem: bar queue, HMM, strategy, risk, orders
├── config.py                  # BROKER, HMM, STRATEGY, RISK, BACKTEST, MONITORING, EXECUTION
├── hmm_engine.py              # Volatility HMM: BIC, fit, save/load, online update, flicker
├── risk_manager.py            # validate_signal + CircuitBreaker
├── logger.py                  # SQLite trade journal → data/trades.db
├── notifier.py                # Discord embeds
├── position_manager.py        # Legacy EOD/cron helpers — not wired by live main.py
├── state_snapshot.json        # Runtime (regime, positions, circuit history)
├── core/
│   └── regime_strategies.py   # StrategyOrchestrator, Signal
├── data/
│   ├── market_data.py         # MarketDataClient: historical + StockDataStream (bars/quotes)
│   ├── feature_engineering.py
│   ├── models/                # volatility_hmm.pkl (train / first run)
│   ├── monitoring/            # dashboard_state.json
│   ├── trades.db
│   └── logs/
├── broker/
│   ├── alpaca_client.py
│   ├── order_executor.py      # BrokerOrderExecutor
│   └── position_manager.py    # BrokerPositionManager + TradingStream
├── backtest/
│   ├── backtester.py
│   └── stress_test.py
├── monitoring/
│   ├── dashboard.py
│   ├── logger.py
│   ├── notifier.py
│   └── streamlit_app.py
├── archive/legacy_pre_regime/ # Old sentiment/signal stack — reference only
├── .env, .env.example
├── requirements.txt
└── tests/
```

### Step 3: Python virtual environment
```bash
cd /path/to/trading-bot-v3
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

Authoritative dependency list: **`requirements.txt`** — core runtime: `alpaca-py`, `hmmlearn`, `scikit-learn`, `numpy`, `scipy`, `pandas`, `ta`, `python-dotenv`, `websocket-client`, `discord-webhook`, `rich`, `streamlit`, `pytest`. **`schedule` / `apscheduler`** are listed but the **live `main.py` path does not use them** for the bar-driven loop.

### Step 4: `.env` (copy from `.env.example`)

- **Alpaca trading keys** — `ALPACA_PAPER_KEY` / `ALPACA_PAPER_SECRET` (and live pair when ready).
- **Market data** — `ALPACA_DATA_FEED` (`auto` \| `iex` \| `sip`); optional `ALPACA_DATA_KEY` / `ALPACA_DATA_SECRET` if data entitlement differs from trading keys.
- **Discord** — `DISCORD_WEBHOOK_URL`.
- **Mode** — `TRADING_MODE=paper` or `live`.
- **Optional monitoring** — `MONITORING_WEBHOOK_URL`, `MONITORING_EMAIL_*`, `MONITORING_SMTP_*` (see `monitoring/notifier.py`).

Never commit `.env`.

---

## Core configuration (`config.py`)

- **`MODE`** — from `TRADING_MODE`; selects Alpaca key pair and base URL.
- **`BROKER`** / **`WATCHLIST`** — universe (`BROKER.symbols`); bars are 5-minute for the live loop.
- **`HMM`** — training windows, BIC search, `model_dir`, flicker/stability thresholds, min confidence.
- **`STRATEGY`** — target allocations and leverage by regime character, rebalance band, uncertainty sizing.
- **`RISK`** — per-trade risk, max exposure/leverage, sector cap, concurrency, spread checks, drawdown reduce/halt tiers, consecutive-loss cooldown.
- **`BACKTEST`** — walk-forward windows, slippage, capital for backtests.
- **`MONITORING`** — dashboard refresh / alert rate limits.
- **`EXECUTION`** — ATR multiples used by strategies / legacy helpers (`STOP_LOSS_ATR_MULT`, `TAKE_PROFIT_ATR_MULT`).

Compatibility shims: `CAPITAL_USD`, `MAX_TRADES_PER_DAY`, `get_position_size_pct`, `get_stop_atr_mult`, etc.

---

## Market data

- **Historical**: `MarketDataClient.get_historical_bars` — used to preload intraday history, train/refit the HMM on **daily** bars (first symbol in `WATCHLIST` as proxy), and for backtests.
- **Live**: `StockDataStream` subscribes to **5-minute bars** and **quotes** for `WATCHLIST`; bar callbacks enqueue work for the main loop.

If no bar arrives for **>15 minutes**, the system sets **`pause_signals`** (stops remain; see `main.py` feed health). Recovery clears the flag when bars are fresh again.

---

## HMM (`hmm_engine.py`)

- **Training**: Gaussian HMM with BIC-driven component count; model persisted under **`data/models/volatility_hmm.pkl`** (see `config.HMM.model_dir`).
- **Online**: each bar, latest feature vector → filtered regime update; exposes **label**, **probability**, **flickering**, **consecutive_bars** stability.
- **Retrain**: **Startup** — missing file or **`.pkl` mtime older than 7 days** (`_load_or_train_hmm`). **In-session** — `_maybe_weekly_retrain` after `last_retrain_at` is set (typically following a train in that process).

---

## Strategy (`core/regime_strategies.py`)

- **`StrategyOrchestrator`** builds signals per symbol from **5m OHLCV** + current **`RegimeState`** (volatility-ranked logic; not the old RSI/VWAP confluence table).
- Signals carry **direction** (long/flat), **entry_price**, **stop_loss**, **take_profit**, **position_size_pct**, **leverage**, and metadata for logging.
- **Rebalance band** (`STRATEGY.rebalance_threshold`): avoids churn when current allocation is already near target.

---

## Risk (`risk_manager.py`)

- **`validate_signal`**: can **approve**, **reject** (with reason), or **approve with modifications** (e.g. size trims).
- **`CircuitBreaker`**: separate **reduce** vs **halt** flags for daily, weekly, and peak drawdown vs `config.RISK` thresholds; on halt the runtime calls **`close_all_positions`**.
- Portfolio snapshot includes equity, cash, positions, daily/weekly PnL from **`TradeLogger`**, flicker rate from HMM.

---

## Orders (`broker/order_executor.py`)

- **Default `submit_order`**: **limit** entry (slight offset from reference price), wait **`limit_timeout_seconds`**, cancel if unfilled, optionally **market** retry.
- **`submit_bracket_order`**: limit/bracket variant with **stop** + **take-profit** legs (available if you wire calls to it).
- **`modify_stop`**: tightens protective **stop** orders when **`_update_trailing_stops`** in `main.py` computes a higher (long) stop from ATR; requires an existing open stop order.

---

## Positions (`broker/position_manager.py`)

- **`sync_on_startup`**: pulls open positions from Alpaca into **`TrackedPosition`**.
- **`start_trade_updates`**: **TradingStream** for fills/cancels to keep local state aligned.
- **`update_position_mark`**: mark-to-market from bar closes + regime label for dashboard.

---

## Logging and telemetry

### SQLite journal (`logger.py`)

Table **`trades`**: `symbol`, `entry_time`, `entry_price`, `qty`, `side`, `stop`, `target`, `exit_*`, `pnl`, `trigger_signals`, `sentiment_score`, `is_day_trade`, `status`.

### Files

- **`data/logs/bot_<session>.log`** — main process logs.
- **`data/monitoring/dashboard_state.json`** — snapshot for Rich/Streamlit monitoring (regime, PnL, DD, positions, recent signals).
- **`state_snapshot.json`** — persisted on shutdown/errors (regime, positions, circuit breaker history).

### Assessment log

Logger **`bot.assessment`** — structured **approve/reject/modify/dry-run** lines per signal.

---

## Discord (`notifier.py`)

Embeds for trade lifecycle, kill switch, EOD summary helpers, etc. **`EventNotifier`** (`monitoring/notifier.py`) adds rate-limited **regime change**, **feed down**, **HMM retrained**, **circuit breaker**, **large PnL** alerts to console/log and optional webhook/email.

---

## Runtime (`main.py`)

1. **Startup**: verify account, load/train HMM, sync positions, optional state snapshot log, start **bar + quote + trade** streams.
2. **Loop**: on each bar — update history, compute features, **regime**, generate signals, **risk** gate, **submit orders** (unless `--dry-run`), **trailing stops**, **circuit breaker**, dashboard write, optional `--dashboard` logging.
3. **CLI**: top-level `--dry-run`, `--train-only`, `--dashboard`. **`--backtest`** consumes remaining argv for the walk-forward CLI; **`--compare`** and **`--stress-test`** on `main.py` are appended into that argv when set (see `main` guard).

There is **no** APScheduler job table in `main.py` for the live loop; scheduling is **event-driven** off the data stream.

---

## Backtesting / tooling

```bash
python main.py --backtest -- --symbols SPY --start 2019-01-01 --end 2024-12-31
python main.py --backtest --compare -- --symbols SPY --start 2019-01-01 --end 2024-12-31
python main.py --backtest --stress-test -- --symbols SPY
```

Implementation: **`backtest/backtester.py`**, **`backtest/stress_test.py`**.

Optional UI:

```bash
streamlit run monitoring/streamlit_app.py
```

(reads `data/monitoring/dashboard_state.json`; run on a machine that can see the bot’s data directory.)

---

## Maintainer checklist

1. Read **`config.py`** + **`.env.example`** before changing constants.
2. Never embed secrets — only env vars / `python-dotenv`.
3. Orders must pass **`RiskManager.validate_signal`** and respect Alpaca clock and buying power.
4. After changing HMM or data feed settings, validate with **`--train-only`** or a short **`--dry-run`** session.
5. Paper is default — flip **`TRADING_MODE`** deliberately for live.
6. If you need **flat by end of session**, implement or operate it outside this `main.py` (legacy EOD helpers exist only on the old `position_manager.py`).

---

## Useful commands

```bash
cd /path/to/trading-bot-v3
source venv/bin/activate

# Train/save HMM and exit (good on a fresh VPS)
python main.py --train-only

# Full pipeline, no orders
python main.py --dry-run

# Live (paper or live per .env)
python main.py

# Inspect recent trades
sqlite3 data/trades.db "SELECT id, symbol, entry_time, side, status, pnl FROM trades ORDER BY entry_time DESC LIMIT 10;"
```

---

## Legacy reference (archive only)

The following applied to **`archive/legacy_pre_regime/`** and **not** to the current `main.py` stack:

- **Signal engine** — VWAP/EMA/RSI/volume **confluence** table, per-symbol thresholds.
- **Sentiment** — Alpaca News + FinBERT cache + optional Claude aggregate.
- **Root `position_manager.py`** — 60s **`sync()`**, APScheduler hooks, **`begin_eod_monitoring`**, **`force_close_all`**.

Use the archive for porting ideas or regression tests, not as a description of production behavior.

---

*Last updated: May 2026 — regime HMM + websocket runtime in repo root; legacy stack in `archive/legacy_pre_regime/`. Read `config.py` for `HMM`, `STRATEGY`, and `RISK` before interpreting behavior.*
