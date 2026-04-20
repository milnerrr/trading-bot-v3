# Trading Bot v3

AI-driven intraday US equities trading bot — Phase 1.

## Stack
- **Broker**: Alpaca Markets API (paper → live)
- **Signals**: VWAP · EMA Cross · RSI · Volume · FinBERT/Claude sentiment (4 of 5 required)
- **Risk**: PDT-compliant (≤3 day trades / rolling 5-day window), 3% daily loss kill switch, EOD flat close
- **Alerts**: Discord webhook
- **Logging**: SQLite trade journal
- **Capital**: ~$3,200 USD starting (margin account)

## Setup

```bash
# 1. Clone and enter project
git clone https://github.com/milnerrr/trading-bot-v3.git
cd trading-bot-v3

# 2. Create virtual environment
python3 -m venv venv
source venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Configure environment
cp .env.example .env
# Edit .env with your Alpaca, Claude, and Discord credentials

# 5. Run in paper mode
python main.py
```

## PDT Rule
The bot is hard-capped at **3 day trades per rolling 5-business-day window** to comply with FINRA's PDT rule (margin account under $25K). Update `MAX_DAY_TRADES_ROLLING_5_DAYS = 999` in `config.py` once account exceeds $25K USD or FINRA reform passes.

## Project Brief
See `trading-bot-brief-claude-updated.md` for full spec. Hand it to Claude Code at session start:
> *"Read `trading-bot-brief-claude-updated.md` fully before we start. This is the full project context."*
