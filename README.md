# Trading Bot v3

Market-regime–oriented US equities scaffold (HMM + allocation wiring in progress). Legacy signal/sentiment/ranking code lives under [`archive/legacy_pre_regime/`](archive/legacy_pre_regime/).

## Stack
- **Broker**: Alpaca Markets API (paper → live) via `alpaca-py`
- **Strategy**: Market regime (HMM parameters and risk rails in `config.py`; live inference not yet wired)
- **Risk**: Daily loss halt (see `config.RISK.daily_dd_halt`), max entries per day, consecutive-loss cooldown, EOD flat close
- **Alerts**: Discord webhook
- **Logging**: SQLite trade journal
- **Runtime**: APScheduler (ET cron + intervals)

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
# Edit .env with your Alpaca and Discord credentials

# 5. Run in paper mode
python main.py
```

## Project brief
See `trading-bot-brief-claude-updated.md` for historical context; confirm `config.py` for current parameters.
