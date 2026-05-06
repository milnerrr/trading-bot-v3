# AI Trading Bot — Phase 1 Project Brief
> Hand this document to Perplexity Computer or Claude Code at the start of every session with: *"Read `trading-bot-brief-claude-updated.md` fully before we start. This is the full project context."*

---

## Project Overview

Automated **intraday** US equities bot that:

- Trades **US equities only** via **Alpaca** (paper first; live when validated).
- Aims to be **flat by end of session** — scheduled **EOD cancel + close** before the regular close, with bracket exits during the day.
- Combines **5-minute bar technicals** (VWAP, EMA cross, RSI, volume, optional **TA-Lib ADX**) with **news sentiment** (**FinBERT** plus **Claude** when the aggregate score is ambiguous).
- Sends alerts to **Discord** and journals trades in **SQLite** (`data/trades.db`).
- Risk rails include **daily loss limit**, **consecutive-loss cooldown**, **max openings per calendar day**, optional **rolling “PDT-style” cap** (journal-based), and **EOD no-new-entries**.

**Not in scope:** separate ML candlestick classifiers beyond the scripted indicator/confluence logic above.

Operational values (`WATCHLIST`, `CAPITAL_USD`, per-ticker risk, sentiment windows, `MAX_DAY_TRADES_ROLLING_5_DAYS`, etc.) live in **`config.py`** and **`.env`** — treat the repo as source of truth, not fixed numbers in this brief.

---

## Account Structure

**Margin account (typical setup under \$25k US equity)**

- Pattern Day Trader (PDT) rules apply when executing multiple day trades in a rolling window on a sub-\$25k margin account.
- The bot implements a **configurable ceiling** via `MAX_DAY_TRADES_ROLLING_5_DAYS` in `config.py`, enforced against **SQLite rows** where `is_day_trade = 1` (written on exit paths — see Position Manager).
- **Check-in note:** README may describe a **`3`**-trade cap while `config.py` might temporarily set **`999`** for testing. Operators must align `MAX_DAY_TRADES_ROLLING_5_DAYS` with real account rules before live trading.

**Why margin matters:** intraday closes free buying power faster than typical cash-account T+1 friction (still validate against your broker policy).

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
├── config.py                 # Merged defaults + per-ticker overrides; env-driven toggles
├── main.py                   # APScheduler entry point, evaluation loop, logging bootstrap
├── signal_engine.py          # Bars → indicators → confluence + trend filter
├── stock_bars.py             # Alpaca bar fetch helpers (SIP / feed edge cases)
├── sentiment.py              # Alpaca news → FinBERT → optional Claude; article SQLite cache
├── position_manager.py       # Sync, kill switches, EOD, PDT-style guard
├── order_executor.py         # Alpaca bracket (market entry + stop + take-profit)
├── notifier.py               # Discord embeds
├── logger.py                 # SQLite trade journal (data/trades.db)
├── backtester.py             # Offline replay
├── backtest_diagnostics.py   # Shared signal-check formatting / diagnostics
├── download_historical_bars.py
├── data/
│   ├── trades.db             # Trade journal (created on first run)
│   ├── logs/                 # Per-session bot + assessment logs
│   └── sentiment_article_cache.sqlite  # FinBERT per-URL cache (optional WAL sidecars)
├── .env                      # Secrets (never commit)
├── .env.example              # Documented template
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

`requirements.txt` includes **TA-Lib** (C library must be installed on the system), **pandas-ta-classic**, **transformers** / **torch**, **alpaca-py**, **anthropic**, **apscheduler**, **discord-webhook**, **pytz**, etc.

### Step 4: `.env` (copy from `.env.example`)
Key groups:

- **Alpaca trading keys** — `ALPACA_PAPER_KEY` / `ALPACA_PAPER_SECRET` (and live pair when ready).
- **Market data** — `ALPACA_DATA_FEED` (`auto` \| `iex` \| `sip`); optional `ALPACA_DATA_KEY` / `ALPACA_DATA_SECRET` if data entitlement differs from trading keys (see comments in `.env.example` and `config.py`).
- **Anthropic** — `ANTHROPIC_API_KEY`; optional `ANTHROPIC_SENTIMENT_MODEL` (default in code: `claude-sonnet-4-6`).
- **Hugging Face** — optional `HF_TOKEN` for friendlier Hub rate limits when downloading FinBERT.
- **Discord** — `DISCORD_WEBHOOK_URL`.
- **Mode** — `TRADING_MODE=paper` or `live`.
- **Sentiment** — `USE_SENTIMENT=true|false`; rolling window / cache TTL / paths (`SENTIMENT_*` vars in `.env.example`).
- **Diagnostics** — `LIVE_VERBOSE_SIGNALS`, `BACKTEST_VERBOSE_SIGNALS`, `BACKTEST_SENTIMENT_USE_CLAUDE`, etc.

Never commit `.env`.

---

## Core configuration (`config.py`)

**High-level model**

- `MODE` selects paper vs live **trading** host; **data keys** may be overridden separately (`ALPACA_DATA_KEY`).
- **`WATCHLIST`** — iterable universe for the live loop (trim or expand here).
- **`DEFAULT_CONFIG`** + **`TICKER_CONFIG`** merge per symbol: RSI bands, sentiment threshold, min ATR, volume multiplier, `position_size_pct`, `signal_confluence`, `stop_atr_mult`, `target_atr_mult`, `use_talib` / `talib_confirmation_mode` / ADX knobs, allowed `trade_directions`.
- Helpers like `get_signal_confluence(symbol)` and `get_confluence_max_slots(symbol)` derive how many discrete checks exist and how many must pass **for that ticker**.
- **`USE_SENTIMENT`** (env: `USE_SENTIMENT`) — when false, sentiment is replaced with **`SENTIMENT_NEUTRAL_SCORE`** (`0.5`) and **omitted from the confluence slot count** (`get_confluence_max_slots`).
- **`TREND_FILTER_ENABLED`** / **`TREND_FILTER_EMA`** — price must be on the “right” side of the configured EMA vs direction (defaults: enabled, **50-period** EMA on the same bars as signals).
- **Capital / rails** — `CAPITAL_USD`, `MAX_DAILY_LOSS_PCT`, `MAX_TRADES_PER_DAY`, `CONSECUTIVE_LOSS_LIMIT`, `MAX_DAY_TRADES_ROLLING_5_DAYS`, `EOD_CLOSE_BUFFER_MIN` (used with scheduled EOD times in `main.py`).

Treat numeric examples in older docs as **non-authoritative**; read `config.py` for current production numbers.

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

### PDT-style rolling guard

- **`pdt_trades_remaining()`** ← `TradeLogger.get_day_trades_rolling_5_days()` counting rows with **`is_day_trade = 1`** and **recent `entry_time`** (implementation uses a **7-day SQL cutoff** to cover five business days — see `logger.py`).
- **`can_trade()`** blocks new entries when remaining ≤ 0 **or** `MAX_TRADES_PER_DAY` entries already opened **today (UTC date on `entry_time`)** or other kill switches active.
- After a successful bracket submit, **`record_day_trade()`** is called — it **does not** insert journal rows; it **notifies** if the rolling allowance is already exhausted (based on **closed** `is_day_trade` rows).

### Kill switch layers (master `can_trade()`)

| Layer | Behavior |
|-------|----------|
| Manual halt | `_halt_trading` blocks |
| EOD flag | After `begin_eod_monitoring`, no new entries |
| Daily loss | Realized P&L today vs `CAPITAL_USD * MAX_DAILY_LOSS_PCT` — halt, notify, **`close_all_positions`** |
| Consecutive losses | Start **30-minute** cooldown + notify when threshold hit |
| PDT remaining | Blocks when exhausted |
| Max trades today | Blocks when **`MAX_TRADES_PER_DAY`** entries opened today |

### EOD

- **`begin_eod_monitoring`** (**15:30 ET** cron in `main.py`) — `_eod_no_new_entries`.
- **`force_close_all`** (**15:45 ET**) — cancel orders, market-close all positions, journal updates, clear local positions.

Also: graceful shutdown hooks attempt **Discord stop notification**, sentiment cache flush, and **`executor.close_all_positions()`** as a safety net.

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
- **`data/logs/assessments_<session>.log`** — per-symbol SKIP/BUY structured lines from `evaluate_and_trade`.

Optional **`sentiment_debug.csv`** when `SENTIMENT_DEBUG_CSV` enabled.

---

## Discord (`notifier.py`)

Embeds include (non-exhaustive): **bot started** (watchlist + log basenames), **pre-market universe**, **market open**, **entries** (stop/target/**PDT remaining** field), **exits**, **kill switch**, **PDT limit**, **EOD summary**, **shutdown**.

Implementation note: the EOD summary’s **PDT Used** value comes from **`get_trades_summary_today`** ( **`is_day_trade = 1` rows opened on the same UTC calendar day as the summary** ). The Discord field title may say “week” in places—track the SQLite query if you rely on this metric literally.

---

## Scheduler (`main.py`, APScheduler, `US/Eastern`)

| Trigger | Job |
|---------|-----|
| **08:00 ET** cron | **`premarket_scan`** — `reset_daily_state`, Discord universe announcement, **`evaluate_and_trade(force=True)`** even if Alpaca says “closed” (pre-market dry run logic) |
| **09:30 ET** cron | **`market_open`** — log + Discord |
| **Every 60s** | **`sync_and_check`** — Alpaca sync + `can_trade()` side effects |
| **Every 5 min** | **`evaluate_and_trade`** — skips when Alpaca market **closed** unless `force` |
| **15:30 ET** | **`begin_eod_monitoring`** |
| **15:45 ET** | **`force_close_all`** |
| **16:15 ET** | **`daily_report`** |

Interval jobs remain registered continuously; **`evaluate_and_trade`** early-returns unless the Alpaca clock reports an open session (except `force=True` path).

---

## Backtesting / tooling

- **`backtester.py`** plus **`download_historical_bars.py`** for offline experimentation.
- Env toggles **`BACKTEST_VERBOSE_SIGNALS`**, **`BACKTEST_SENTIMENT_USE_CLAUDE`** control noise vs fidelity.
- Corpus caching flags documented in `.env.example` (`BACKTEST_NEWS_CACHE`, etc.).

---

## Maintainer checklist (sessions)

1. **Read `config.py` + `.env.example` before proposing constants** — the merged ticker map is the strategy definition.
2. **Never embed secrets** — only `python-dotenv` / env vars.
3. **Order submissions** must respect **`can_trade()`**, symbol **`has_position`**, Alpaca clock, buying power, and **`pdt_trades_remaining()` > 0** when the rolling cap matters.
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

*Last updated: May 2026 — aligns with repo layout: Alpaca multi-feed bars, TA-Lib ADX hook, ticker merge map, SQLite article sentiment cache, and APScheduler timings in `main.py`. Confirm `CAPITAL_USD`, `WATCHLIST`, and `MAX_DAY_TRADES_ROLLING_5_DAYS` in `config.py` before interpreting risk.*
