# SPY Noise-Boundary Intraday Momentum Bot

An automated intraday trading system for SPY, built in Python and deployed to AWS EC2. It implements a noise-boundary momentum strategy with VWAP-based exits on Alpaca, and is engineered around the disciplines that matter for any system making automated, consequential decisions on live data: rigorous out-of-sample validation, backtest-to-live parity checking, explicit risk controls, and a full automated test suite.

The active system lives in `src/`. A previous crypto and Hidden Markov Model (HMM) regime-detection runtime is retained under `archive/` for reference.

## Why this repository is structured the way it is

Trading on probabilistic signals faces the same fundamental engineering challenge as any other stochastic system: a strategy that looks compelling on a single backtest can be overfitted, structurally leaky, or exhibit materially different behaviour once it goes live in production. This codebase is built to guard against that:

- **Walk-forward validation, not single backtests.** `src/backtest/walk_forward.py` optimises parameters on rolling in-sample windows and evaluates strictly out-of-sample, with a purge gap between train and test folds to prevent look-ahead leakage. Selected parameters are frozen before the test window is ever touched.
- **Backtest-to-live parity checking.** `src/backtest/parity_checker.py` compares the event stream produced by the backtest replay engine against a reference stream event-by-event within a numerical tolerance, so divergence between simulated and live behaviour is detected rather than assumed away.
- **Event-replay backtester.** The backtest engine (`src/backtest/`) replays market data through the same broker, order-manager and executor abstractions used in live trading, so the simulated and live code paths stay aligned.
- **Explicit risk management.** `src/risk/risk_manager.py` centralises position sizing and risk rejection so that risk logic is testable and auditable rather than scattered through the strategy.
- **Comprehensive automated tests.** 95 unit tests across the strategy, backtester, broker, order manager, risk manager and validation tooling, including dedicated look-ahead and parity tests.

## Architecture

```
src/
  strategy/      # noise-boundary signal logic, VWAP, signal engine
  backtest/      # event-replay engine, walk-forward optimiser, parity checker, metrics
  broker/        # Alpaca client and order manager abstraction
  execution/     # order execution
  risk/          # centralised risk manager
  data/          # market data and VIX data providers
  utils/         # logging, market hours, notifications
scripts/         # backtest, walk-forward, validation-batch and sweep tooling
config/          # JSON strategy and backtest configuration
deployment/      # systemd unit for EC2 deployment
tests/           # 95 unit tests
```

## Stack

- Python 3.11
- Alpaca via `alpaca-py`, using SIP market data for accurate VWAP
- `pandas` / `numpy` for the data and backtest pipeline
- JSON-driven strategy and backtest configuration
- Discord webhook notifications
- `pytest` for the test suite
- Deployed to AWS EC2 as a `systemd` service (see `deployment/spy-bot.service`)

## Setup

```bash
python3.11 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

Please note that Live trading requires a set of Alpaca API keys. Fill in `ALPACA_API_KEY`, `ALPACA_SECRET_KEY` and optional Discord settings in `.env`. No credentials are committed to the repository; `.env` is git-ignored and only `.env.example` (placeholders) is tracked.

## Run

```bash
python main.py --dry-run                              # initialise runtime without starting live streams
python src/main.py                                    # live run
python scripts/backtest.py --symbol SPY --start 2020-01-01
python scripts/run_walk_forward_backtest.py           # walk-forward out-of-sample validation
python scripts/run_parity_replay.py                   # backtest-to-live parity check
```

`--dry-run` initialises the runtime without starting Alpaca websocket streams. Alpaca credentials are still required because account equity and buying power are checked at startup.

## Test

```bash
pytest tests/ -v
flake8 --max-line-length=120 --exclude=venv,archive,.git,__pycache__ src tests scripts/backtest.py
```

## Disclaimer

This is a personal research project. It is not financial advice and is provided for educational and demonstration purposes only. Trading carries risk of loss.

## Licence

MIT
