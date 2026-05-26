# SPY Noise-Boundary Intraday Momentum Bot

This repository now implements the SPY Noise-Boundary Intraday Momentum strategy with VWAP-based exits on Alpaca. The active bot lives in `src/`; the previous crypto and HMM runtime has been archived under `archive/crypto/`.

## Stack

- Python 3.11+
- Alpaca via `alpaca-py`
- Alpaca SIP market data for accurate VWAP
- JSON strategy config in `config/strategy_config.json`
- Discord webhook notifications via `aiohttp`
- `pytest` for the active unit suite

## Setup

```bash
python3.11 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

Fill in `ALPACA_API_KEY`, `ALPACA_SECRET_KEY`, and optional Discord settings in `.env`.

## Run

```bash
# From the repository root (recommended):
python main.py --dry-run

# These also work from the repo root:
python src/main.py --dry-run
python scripts/backtest.py --symbol SPY --start 2020-01-01
```

`--dry-run` initialises the runtime without starting Alpaca websocket streams. Alpaca credentials are still required because account equity and buying power are checked at startup.

## Test

```bash
pytest tests/ -v
flake8 --max-line-length=120 --exclude=venv,archive,.git,__pycache__ src tests scripts/backtest.py
```
