# AI Trading Bot — Phase 1 Project Brief
> Hand this document to Perplexity Computer or Claude Code at the start of every session with: *"Read `trading-bot-brief-claude-updated.md` fully before we start. This is the full project context."*

---

## Current repo status (May 2026)

The live codebase is a **market-regime scaffold**: `config.py` holds **Broker / HMM / strategy / risk / backtest / monitoring** sections; `main.py` runs **APScheduler** with sync, EOD, and a **regime evaluation stub** (no HMM inference or orders yet). The previous signal + sentiment + ranking + old backtester live in **`archive/legacy_pre_regime/`** (reference only).

Treat **`config.py`** and **`.env`** as source of truth for parameters. Much of the narrative below describes the **archived** design; use it for historical context only.

---

## Project Overview (archived direction)

Earlier design goals included:

- Trades **US equities only** via **Alpaca** (paper first; live when validated).
- **Flat by end of session** — scheduled **EOD cancel + close**, with exits during the day.
- **5-minute bar technicals** plus optional sentiment — superseded by the regime roadmap.

**Not in scope (current scaffold):** FinBERT/Claude sentiment pipeline in production (see archive).

---

## Account structure

**Broker policy** (margin vs cash, day-trade counts, buying power) is **your** responsibility. The bot does **not** implement FINRA pattern-day-trader limits; it uses **`config.RISK`** (e.g. `max_daily_trades`, drawdown halts) and the trade journal’s `is_day_trade` flag for bookkeeping only.

---

## Environment Setup (Mac)

### Step 1: Prerequisites
```bash
# Confirm Python 3.11+ (project uses modern typing / deps)
python3 --version

# pyenv optional
brew install pyenv
pyenv install 3.11.9
pyenv global 3.11.9
```

### Step 2: Project layout (repository root)
```
trading-bot-v3/
├── config.py                 # Regime scaffold: Broker, HMM, strategy, risk, backtest, monitoring
├── main.py                   # APScheduler: sync, regime stub, EOD
├── stock_bars.py             # Alpaca bar fetch helpers (SIP / feed edge cases)
├── position_manager.py       # Sync, kill switches, EOD
├── order_executor.py         # Alpaca market entry + OCO exits (transitional ATR defaults)
├── notifier.py               # Discord embeds
├── logger.py                 # SQLite trade journal (data/trades.db)
├── archive/legacy_pre_regime/  # Old signal_engine, sentiment, ranking, backtester, tests
├── data/
│   ├── trades.db
│   └── logs/
├── .env
├── .env.example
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

`requirements.txt` includes **alpaca-py**, **hmmlearn**, **scikit-learn**, **ta**, **apscheduler**, **discord-webhook**, **pytz**, **rich**, **schedule**, etc. (see file for the authoritative list).

### Step 4: `.env` (copy from `.env.example`)
Key groups:

- **Alpaca trading keys** — `ALPACA_PAPER_KEY` / `ALPACA_PAPER_SECRET` (and live pair when ready).
- **Market data** — `ALPACA_DATA_FEED` (`auto` \| `iex` \| `sip`); optional `ALPACA_DATA_KEY` / `ALPACA_DATA_SECRET` if data entitlement differs from trading keys (see comments in `.env.example` and `config.py`).
- **Discord** — `DISCORD_WEBHOOK_URL`.
- **Mode** — `TRADING_MODE=paper` or `live`.
- **Market data** — `ALPACA_DATA_FEED`, optional separate data keys (see `.env.example`).

Never commit `.env`.

---

## Core configuration (`config.py`)

**Current model**

- `MODE` / Alpaca keys / optional **data** key override and **`ALPACA_BARS_FEED`** — unchanged pattern for API access.
- **`BROKER`** — `timeframe`, `symbols`, `paper` (mirrors `MODE` for display).
- **`HMM`**, **`STRATEGY`**, **`RISK`**, **`BACKTEST`**, **`MONITORING`** — regime and risk parameters (see dataclass instances in code).
- **Compatibility shims** — `WATCHLIST`, `CAPITAL_USD`, `MAX_TRADES_PER_DAY`, `MAX_DAILY_LOSS_PCT`, `get_position_size_pct`, etc., map into the sections above for `position_manager` / `order_executor` until the regime engine owns sizing.

Treat narrative examples in the rest of this brief as **historical** unless they match `config.py`.

---

## Market data (`signal_engine.py` + `stock_bars.py`)

- Pulls **5-minute OHLCV** from Alpaca’s historical stock client using **`config.ALPACA_DATA_KEY`** (with `config.ALPACA_BARS_FEED` / optional SIP-safe pathing).
- Computes **VWAP**, **EMA(9)**, **EMA(21)**, **EMA(TREND_FILTER_EMA)**, **RSI(14)**, **ATR(14)**, **20-bar volume average** via **pandas-ta-classic**.
- Optional **TA-Lib ADX** confirmation when `use_talib` + `talib_confirmation_mode == "adx"` for that symbol — adds a **sixth** confluence slot when sentiment is on (five “base” tech + sentiment + ADX when enabled).

---

## Signal engine / confluence

A direction **wins** if:

1. Its **passing check count** ≥ that symbol’s `signal_confluence`, **and**
2. **Trend filter** allows it (close vs trend EMA), **and**
3. Live loop gates (flat for symbol, `can_trade()`, market open for real orders, etc.) pass.

**Per-side checks (conceptual)**

| Slot | Long idea | Short idea |
|------|-----------|------------|
| VWAP | Close > VWAP | Close < VWAP |
| EMA cross | EMA9 > EMA21 | EMA9 < EMA21 |
| RSI | RSI > `rsi_long_min` | RSI < `rsi_short_max` |
| Volume | Volume > `volume_multiplier` × 20-bar avg | Same |
| Sentiment *(if `USE_SENTIMENT`)* | Score > `sentiment_threshold` | Score < `1 - sentiment_threshold` |
| TA-Lib ADX *(if enabled)* | ADX ≥ `adx_min` | Same |

**Confidence** in logs is the count of passing checks for the chosen side; **required** is `signal_confluence`. **Total slots** = `get_confluence_max_slots(symbol)` (5–6 depending on TA-Lib + sentiment).

**Bracket exits** use per-symbol **`stop_atr_mult`** and **`target_atr_mult`** against **ATR(14)** at signal time (see `order_executor.submit_bracket_order`).

---

## Sentiment (`sentiment.py`)

**Live path**

1. Fetch recent headlines via **Alpaca News** (`NewsClient` using trading keys).
2. Keep articles whose `published_at` falls in a **rolling window** (`SENTIMENT_ROLLING_WINDOW_HOURS`, default **8h** unless overridden in env).
3. For each article, reuse or compute a **cached FinBERT-derived score** in **`SENTIMENT_ARTICLE_CACHE_PATH`** (SQLite, keyed by URL hash; TTL `SENTIMENT_ARTICLE_CACHE_TTL_HOURS`). Debounced flush + explicit flush on shutdown (`flush_article_sentiment_cache`).
4. **Aggregate** = mean of per-article scores (0, 0.5 neutral bucket, or 1.0 style mapping from FinBERT pipeline — see implementation).
5. If aggregate is in **[0.4, 0.6]** and Claude is enabled, call **Anthropic** once on the in-window headlines (`temperature=0`, model from `ANTHROPIC_SENTIMENT_MODEL`). Parse a single **0..1** float; on failure, fall back to **neutral 0.5** for that Claude attempt.
6. If **no eligible articles** in the window → **neutral `SENTIMENT_NEUTRAL_SCORE`** (0.5) with **no** FinBERT/Claude work.

**Backtests** can mirror live or disable Claude via `BACKTEST_SENTIMENT_USE_CLAUDE` for speed.

---

## Position manager (`position_manager.py`)

### State & sync

- **`sync()`** every **60s** (`main.sync_and_check`): reconciles Alpaca positions into `positions`; if a tracked symbol disappears from the API, attempts **journal exit** + Discord **exit** notification (price may be approximate — see `log_exit` call sites).
- **Never open a second position** in the same symbol in the live loop — `has_position(symbol)` short-circuits evaluation.

### Kill switch layers (master `can_trade()`)

| Layer | Behavior |
|-------|----------|
| Manual halt | `_halt_trading` blocks |
| EOD flag | After `begin_eod_monitoring`, no new entries |
| Daily loss | Realized P&L today vs `CAPITAL_USD * MAX_DAILY_LOSS_PCT` (from `RISK.daily_dd_halt`) — halt, notify, **`close_all_positions`** |
| Consecutive losses | Cooldown (`RISK.consecutive_loss_cooldown_minutes`) + notify when `CONSECUTIVE_LOSS_LIMIT` hit |
| Max trades today | Blocks when **`MAX_TRADES_PER_DAY`** entries opened today |

### EOD

- **`begin_eod_monitoring`** (**15:30 ET** cron in `main.py`) — `_eod_no_new_entries`.
- **`force_close_all`** (**15:45 ET**) — cancel orders, market-close all positions, journal updates, clear local positions.

Also: graceful shutdown hooks attempt **Discord stop notification** and **`executor.close_all_positions()`** as a safety net.

---

## Orders (`order_executor.py`)

- **Market** parent with **`order_class="bracket"`** — `stop_loss.stop_price`, `take_profit.limit_price` from ATR multiples.
- **Sizing** ≈ **`CAPITAL_USD * position_size_pct(symbol)`** ÷ price (fractional qty rounded — see code). The `confluence` argument is **not** currently used for sizing.
- Guards: Alpaca clock (market open), buying power, positive qty.

---

## Logging & telemetry

### SQLite journal (`logger.py`)

Table **`trades`**: symbol, entry/exit timestamps, qty, side, stop, target, PnL, `trigger_signals`, `sentiment_score`, `is_day_trade`, `status` (`open` / `closed` / `eod_close`, etc.).

### Files

- **`data/logs/bot_<session>.log`** — main process logs.
- **`data/logs/assessments_<session>.log`** — structured lines from the regime stub / future evaluator.

---

## Discord (`notifier.py`)

Embeds include (non-exhaustive): **bot started**, **pre-market universe**, **market open**, **entries**, **exits**, **kill switch**, **EOD summary** (includes same-day `is_day_trade` open count from the journal), **shutdown**.

---

## Scheduler (`main.py`, APScheduler, `US/Eastern`)

| Trigger | Job |
|---------|-----|
| **08:00 ET** cron | **`premarket_scan`** — `reset_daily_state`, Discord universe announcement |
| **09:30 ET** cron | **`market_open`** — log + Discord |
| **Every 60s** | **`sync_and_check`** — Alpaca sync + `can_trade()` side effects |
| **Every N min** | **`regime_evaluate_stub`** — logs only (`MONITORING.regime_eval_interval_minutes`) |
| **15:30 ET** | **`begin_eod_monitoring`** |
| **15:45 ET** | **`force_close_all`** |
| **16:15 ET** | **`daily_report`** |

Interval jobs remain registered continuously; the **regime stub** early-returns when Alpaca reports the market is closed.

---

## Backtesting / tooling

- Legacy **`backtester.py`** and **`download_historical_bars.py`** are under **`archive/legacy_pre_regime/`**. New backtests should use **`config.BACKTEST`** parameters when implemented.

---

## Maintainer checklist (sessions)

1. **Read `config.py` + `.env.example` before proposing constants** — the merged ticker map is the strategy definition.
2. **Never embed secrets** — only `python-dotenv` / env vars.
3. **Order submissions** must respect **`can_trade()`**, symbol **`has_position`**, Alpaca clock, and buying power.
4. **Bracket exits** preferred at submission for entries (stop + profit legs).
5. **EOD path is mandatory operationally** — scheduled close + shutdown safety net.
6. **Paper is default** — flip `TRADING_MODE` deliberately for live.

---

## Useful commands

```bash
cd /path/to/trading-bot-v3
source venv/bin/activate

# Run scheduler + trading loop
python main.py

# Inspect recent trades
sqlite3 data/trades.db "SELECT id, symbol, entry_time, side, status, pnl FROM trades ORDER BY entry_time DESC LIMIT 10;"

# Recent “day-trade” flagged rows (schema uses is_day_trade)
sqlite3 data/trades.db "SELECT entry_time, symbol, is_day_trade FROM trades WHERE is_day_trade=1 ORDER BY entry_time DESC LIMIT 20;"
```

---

*Last updated: May 2026 — market-regime scaffold in repo root; legacy stack in `archive/legacy_pre_regime/`. Read `config.py` for `BROKER`, `HMM`, `STRATEGY`, and `RISK` before interpreting behavior.*
