# AI Trading Bot — Phase 1 Project Brief
> Hand this document to Perplexity Computer or Claude Code at the start of every session with: *"Read `trading-bot-brief-claude-updated.md` fully before we start. This is the full project context."*

---

## Project Overview

Build an automated intraday day trading bot that:
- Trades **US Equities only** (Phase 1)
- Opens and closes **all positions within the same market day** (flat at close — no overnight holdings)
- Uses **AI-driven signals**: NLP news sentiment (**FinBERT + Claude fallback**) + ML candlestick pattern recognition
- Operates via **Alpaca Markets API** (paper trading first, live when validated)
- Sends trade alerts and daily P&L summaries to **Discord webhook**
- Starting capital: **under $5,000 AUD** (~$3,000–3,200 USD equivalent)

---

## Account Structure

**Account type: Margin account (under $25,000 USD)**

A margin account is used (not a cash account) to avoid T+1 settlement delays. However, because the account starts under $25,000 USD, the **Pattern Day Trader (PDT) rule** must be respected:

- The PDT rule is a FINRA regulation requiring a minimum $25,000 equity in a margin account to execute 4+ day trades in any rolling 5-business-day window
- To avoid being flagged as a Pattern Day Trader, the bot is **hard-capped at 3 day trades per rolling 5-business-day period**
- This limit is enforced by the kill switch layer — no new day trades open once the rolling counter hits 3
- When FINRA's PDT rule reform receives SEC approval (expected 2026), update `MAX_DAY_TRADES_ROLLING_5_DAYS = 999` in `config.py` to remove the restriction
- When account equity grows above $25,000 USD, the same config update applies

**Key benefit of margin over cash account:**
- Buying power recycles **instantly** when a position closes intraday — no waiting for T+1 settlement before the next trade can be entered

---

## Environment Setup (Mac)

### Step 1: Prerequisites
```bash
# Confirm macOS 13.0+ and Python 3.11+
python3 --version

# Install Homebrew if not present
/bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)"

# Install pyenv for Python version management
brew install pyenv
pyenv install 3.11.9
pyenv global 3.11.9
```

### Step 2: Install Claude Code
```bash
# Native installer (recommended — npm method deprecated January 2026)
curl -fsSL https://claude.ai/install.sh | bash

# Verify install
claude --version
claude --doctor
```
> Requires Claude Pro ($20/mo) or Max ($100/mo) subscription at claude.ai

### Step 3: Project Folder Structure
```
~/trading-bot-v3-v3/
├── config.py              # All environment variables and toggles
├── main.py                # Entry point / scheduler
├── signal_engine.py       # Technical indicator logic
├── sentiment.py           # FinBERT + Claude news scoring
├── position_manager.py    # State tracking, EOD close, kill switch, PDT counter
├── order_executor.py      # Alpaca order placement wrapper
├── notifier.py            # Discord webhook alerts
├── logger.py              # SQLite trade journal
├── backtester.py          # Offline strategy validation
├── data/
│   └── trades.db          # SQLite database
├── .env                   # API keys (never commit to Git)
├── .gitignore
└── requirements.txt
```

### Step 4: Python Virtual Environment
```bash
cd ~/trading-bot-v3
python3 -m venv venv
source venv/bin/activate

# Install all dependencies
pip install alpaca-py pandas-ta transformers torch anthropic \
            apscheduler python-dotenv discord-webhook \
            requests pandas numpy pytest
```

### Step 5: .env File (Never commit this)
```
# Alpaca — Paper
ALPACA_PAPER_KEY=your_paper_api_key
ALPACA_PAPER_SECRET=your_paper_secret_key

# Alpaca — Live (leave blank until ready)
ALPACA_LIVE_KEY=
ALPACA_LIVE_SECRET=

# Claude (for complex news analysis fallback)
CLAUDE_API_KEY=your_claude_key

# Discord
DISCORD_WEBHOOK_URL=your_discord_webhook_url

# Mode toggle
TRADING_MODE=paper   # change to "live" when ready
```

### Step 6: Install Alpaca MCP Server (for Claude Code interaction)
```bash
git clone https://github.com/alpacahq/alpaca-mcp-server.git ~/alpaca-mcp
cd ~/alpaca-mcp
pip install -r requirements.txt

# Add to Claude Code MCP config (~/.claude/mcp.json)
# Claude Code will help you configure this on first run
```

---

## Core Configuration (config.py)

```python
import os
from dotenv import load_dotenv
load_dotenv()

MODE = os.getenv("TRADING_MODE", "paper")  # "paper" or "live"

ALPACA_KEY    = os.getenv("ALPACA_PAPER_KEY") if MODE == "paper" else os.getenv("ALPACA_LIVE_KEY")
ALPACA_SECRET = os.getenv("ALPACA_PAPER_SECRET") if MODE == "paper" else os.getenv("ALPACA_LIVE_SECRET")
BASE_URL      = "https://paper-api.alpaca.markets" if MODE == "paper" else "https://api.alpaca.markets"

CLAUDE_KEY    = os.getenv("CLAUDE_API_KEY")
DISCORD_URL   = os.getenv("DISCORD_WEBHOOK_URL")

# === INSTRUMENT UNIVERSE ===
WATCHLIST = ["TSLA", "NVDA", "AMZN", "AMD", "AAPL", "META", "SPY", "QQQ"]

# === RISK PARAMETERS ===
CAPITAL_USD         = 3200          # Starting capital
MAX_POSITION_SIZE   = 0.05          # Max 5% of capital per trade
MAX_DAILY_LOSS_PCT  = 0.03          # Kill switch: halt if day P&L hits -3%
MAX_TRADES_PER_DAY  = 3             # Cap on round-trips per session (PDT-aware)
CONSECUTIVE_LOSS_LIMIT    = 3       # Pause 30 mins after 3 losses in a row
EOD_CLOSE_BUFFER_MIN      = 15      # Close all positions 15 min before market close

# === PDT GUARD (margin account under $25K) ===
# Hard cap: max 3 day trades in any rolling 5-business-day window
# Prevents Pattern Day Trader flag from FINRA
# Update to 999 when: (a) FINRA PDT reform passes SEC approval, OR (b) equity > $25,000 USD
MAX_DAY_TRADES_ROLLING_5_DAYS = 3

# === SIGNAL THRESHOLDS ===
MIN_VOLUME_MULTIPLIER = 1.5         # Entry bar volume must be 1.5x the 20-bar avg
MIN_ATR              = 1.50         # Minimum ATR(14) in USD to trade a stock
RSI_LONG_MIN         = 55           # RSI must be above this for long entries
RSI_SHORT_MAX        = 45           # RSI must be below this for short entries
SENTIMENT_THRESHOLD  = 0.55         # Final sentiment score threshold to allow longs
SIGNAL_CONFLUENCE    = 4            # Minimum signals that must agree (out of 5)
                                    # Raised to 4 (from 3) due to PDT 3-trade cap
                                    # — only enter the very best setups

# === ATR-BASED EXITS ===
STOP_LOSS_ATR_MULT   = 1.0          # Stop = entry - 1.0x ATR
TAKE_PROFIT_ATR_MULT = 1.5          # Target = entry + 1.5x ATR
```

---

## Signal Engine Logic (signal_engine.py)

The bot uses a **confluence model** — a trade is only entered if at least 4 of 5 signals agree (raised from 3 to 4 to ensure only the highest-quality setups are taken within the 3-trade-per-5-day PDT limit).

| Signal | Condition for LONG | Role |
|---|---|---|
| **VWAP** | Price > VWAP | Trend/bias filter |
| **EMA Cross** | 9 EMA > 21 EMA on 5-min bars | Momentum trigger |
| **RSI(14)** | RSI > 55 | Momentum confirmation |
| **Volume** | Current bar > 1.5x 20-bar average | Conviction filter |
| **Sentiment** | FinBERT/Claude score > 0.55 | News pre-filter |

**Sentiment layer logic:**
- **FinBERT** (local HuggingFace model): Fast scan of all news — runs on every cycle
- **Claude** (Anthropic API): Called only when FinBERT returns ambiguous scores (0.4–0.6 range) — minimises API cost

**ATR-based exits (set at order entry as bracket/OCO orders):**
- Stop Loss = Entry Price − (1.0 × ATR14)
- Take Profit = Entry Price + (1.5 × ATR14)

---

## Claude Sentiment Implementation Notes

`sentiment.py` must use a two-stage sentiment process:

1. Run FinBERT locally on every relevant news item.
2. If the FinBERT score is ambiguous (between 0.40 and 0.60 inclusive), call Claude via the Anthropic Python SDK.
3. Claude must return a single numeric sentiment score between 0 and 1, where:
   - 0.0 = strongly bearish
   - 0.5 = neutral
   - 1.0 = strongly bullish
4. The final sentiment score is:
   - FinBERT score directly when score < 0.40 or > 0.60
   - Claude-refined score when FinBERT is in the ambiguous band
5. Long entries are allowed only when final sentiment score > `SENTIMENT_THRESHOLD`.
6. Claude calls must use `temperature=0` to reduce randomness.
7. If the Claude API fails, times out, or returns invalid output:
   - log the error
   - fall back to the raw FinBERT score
   - do not crash the trading loop
8. Never hardcode API keys; use `.env` + `python-dotenv` only.
9. Keep the sentiment module isolated so the Claude provider can be swapped later if needed.

---

## Position Manager Logic (position_manager.py)

### State Tracking
```python
# Local state is always reconciled against Alpaca live API
# Never rely solely on in-memory state

class PositionManager:
    positions = {}         # symbol -> {qty, entry_price, entry_time, side, stop, target, trigger}
    day_trade_log = []     # List of day trade timestamps (rolling 5-day PDT counter)

    def sync(self):
        # Pull live positions from Alpaca every 60 seconds
        # Reconcile with local dict

    def is_flat(self):
        # True if no open positions

    def has_position(self, symbol):
        # Check before sending new entry orders

    def pdt_trades_remaining(self):
        # Count day trades in the last 5 business days
        # Return MAX_DAY_TRADES_ROLLING_5_DAYS minus that count
        # Return 0 if at the limit — blocks new entries

    def record_day_trade(self, timestamp):
        # Log a completed day trade (same-day open+close)
        # Prune entries older than 5 business days
```

### Kill Switch Layers
| Layer | Trigger | Action |
|---|---|---|
| Per-trade stop | Price hits Stop Loss level | Auto-exit via bracket order |
| Daily loss limit | Day P&L ≤ −3% of capital | Halt all trading, close open positions, Discord alert |
| Consecutive losses | 3 losses in a row | 30-minute cooling off period |
| PDT guard | Rolling 5-day day trade count = 3 | Block all new day trade entries until oldest rolls off |
| Max trades today | 3 round-trips reached for the day | No new entries for rest of session |
| EOD close | 15 minutes before market close | Close all positions, cancel all orders |

### EOD Flat-Close Mechanism
```python
# Run every minute from 3:30pm ET
def eod_close_check():
    minutes_to_close = get_minutes_to_market_close()
    if minutes_to_close <= 15:
        close_all_positions(cancel_open_orders=True)
        halt_new_entries()  # Block new orders for rest of session
```

---

## Trade Logging (SQLite)

Every trade logs:
```
symbol | entry_time | entry_price | qty | side | stop | target |
exit_time | exit_price | pnl | trigger_signals | sentiment_score |
is_day_trade | status
```

---

## Discord Notifications

Send alerts for:
- ✅ New position opened (symbol, direction, entry, stop, target, PDT trades remaining today)
- 🔴 Position closed (P&L, reason: stop/target/EOD/manual)
- ⚠️ Kill switch triggered (reason + current day P&L)
- 🚫 PDT limit reached (rolling 5-day cap hit, next available date)
- 📊 End of day summary (trades taken, win/loss, total P&L, win rate, PDT trades used this week)

---

## Scheduler (main.py using APScheduler)

| Time (ET) | Task |
|---|---|
| 8:00am | Pre-market scan — filter watchlist by ATR and news activity |
| 9:30am | Market open — start trading loop |
| Every 60s | Sync positions with Alpaca, check kill switch + PDT counter |
| Every 5min | Calculate indicators on new bars, evaluate signals |
| 3:30pm | Begin EOD monitoring — no new entries |
| 3:45pm | Force close all positions |
| 4:15pm | Generate and send daily P&L + PDT usage report to Discord |

---

## Phase 1 Development Sequence

| Week | Milestone |
|---|---|
| 1–2 | Environment setup, Alpaca paper margin account connected, live data streaming working |
| 3–4 | Signal engine built — VWAP, EMA, RSI, ATR, Volume indicators on 5-min bars |
| 5–6 | FinBERT sentiment integrated as pre-filter; Claude fallback wired up |
| 7–8 | PositionManager, SQLite logger, EOD close, all kill switch layers including PDT counter |
| 9–10 | Discord alerts working; Alpaca MCP server configured for Claude monitoring |
| 11–12 | Full automated paper trading — review daily journals |
| 13+ | Tune signal thresholds; target 55%+ win rate before going live |

---

## Task Instructions for Perplexity Computer

When implementing this brief, make the following code changes:

1. Update `requirements.txt`
   - remove `openai`
   - add `anthropic`

2. Update `.env.example` or `.env` documentation
   - remove `OPENAI_API_KEY`
   - add `CLAUDE_API_KEY`

3. Update `config.py`
   - remove `OPENAI_KEY`
   - add `CLAUDE_KEY = os.getenv("CLAUDE_API_KEY")`

4. Update `sentiment.py`
   - keep local FinBERT scoring
   - replace the GPT-4o fallback with Claude via the Anthropic SDK
   - ensure Claude is only called for ambiguous FinBERT scores between 0.40 and 0.60
   - return a numeric score between 0 and 1
   - enforce deterministic settings where possible
   - add exception handling and fallback to FinBERT score on API failure

5. Update code comments and docstrings
   - replace references to OpenAI / GPT-4o with Claude / Anthropic

6. Validate the sentiment path
   - confirm the trading loop still runs in paper mode
   - confirm no hard dependency on OpenAI remains
   - confirm imports, env vars, and config names are consistent everywhere

7. Do not change:
   - Alpaca integration
   - PDT guard logic
   - bracket/OCO order behaviour
   - EOD forced flat close
   - SQLite logging structure
   - Discord notifications

---

## Key Rules for Claude Code Sessions

1. **Always check `config.py` before suggesting any hardcoded values** — all params live there
2. **Never write API keys into code** — use `.env` + `python-dotenv` only
3. **All order submissions must check `is_flat()` or `has_position()` AND `pdt_trades_remaining() > 0` first**
4. **Every trade entry must use a bracket/OCO order** — stop and target set at submission, not monitored manually
5. **The EOD close function must run regardless of any other system state** — it is never optional
6. **Log everything to SQLite** — entries, exits, signals, fills, errors, PDT counter events
7. **Paper mode is the default** — changing `TRADING_MODE=live` in `.env` is the only path to live trading
8. **The PDT counter is a hard stop** — when `pdt_trades_remaining() == 0`, no new entries under any circumstances until the rolling window clears

---

## PDT Rule Upgrade Path

| Condition | Action |
|---|---|
| FINRA PDT reform passes SEC approval (expected 2026) | Set `MAX_DAY_TRADES_ROLLING_5_DAYS = 999` in config.py |
| Account equity grows above $25,000 USD | Same config update — PDT rule no longer applies |
| Either of the above | Also raise `MAX_TRADES_PER_DAY` from 3 to 6 and lower `SIGNAL_CONFLUENCE` from 4 back to 3 |

---

## Useful Commands

```bash
# Start Claude Code in project folder
cd ~/trading-bot-v3 && claude

# Run bot in paper mode
source venv/bin/activate && python main.py

# Check open positions
python -c "from position_manager import PositionManager; pm = PositionManager(); pm.sync(); print(pm.positions)"

# Check PDT trades remaining this week
python -c "from position_manager import PositionManager; pm = PositionManager(); print('PDT trades remaining:', pm.pdt_trades_remaining())"

# Query trade log
sqlite3 data/trades.db "SELECT * FROM trades ORDER BY entry_time DESC LIMIT 10;"

# Check rolling PDT usage
sqlite3 data/trades.db "SELECT entry_time, symbol, pnl FROM trades WHERE is_day_trade=1 AND entry_time >= date('now', '-5 days');"
```

---

*Last updated: April 2026 | Capital: ~$3,200 USD | Account: Margin (under $25K PDT limit) | Mode: Paper | Exchange: US Equities (Alpaca)*
