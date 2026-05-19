# AGENTS.md

## Cursor Cloud specific instructions

### Overview

Trading Bot V3 is a single-process Python application for algorithmic trading via Alpaca (equities and crypto). There is no Docker, no database server, no multi-service setup. SQLite is embedded (file-based).

### Environment

- **Python 3.11** is required (see `.python-version`). The VM ships with 3.12 by default; Python 3.11 must be installed via `deadsnakes` PPA.
- Virtual environment lives at `venv/` in the repo root. Activate with `source venv/bin/activate`.
- Dependencies: `pip install -r requirements.txt`
- Copy `.env.example` to `.env` and fill in Alpaca API keys to run the live bot or dry-run mode.
- Data directories (`data/logs/`, `data/models/`, `data/monitoring/`) are created automatically by the bot on startup, but `mkdir -p` them if running tests that touch those paths.

### Running tests

```bash
source venv/bin/activate
python -m pytest tests/ -v
```

All 234 tests pass without any external API keys — they mock all Alpaca calls. Tests take ~4-5 minutes on a typical cloud VM due to HMM training in some test cases.

### Linting

No project-level linter config (no `pyproject.toml`, `.flake8`, or `setup.cfg`). Run flake8 excluding `venv/` and `archive/`:

```bash
flake8 --max-line-length=120 --exclude=venv,archive,.git,__pycache__ .
```

### Running the application

The bot requires valid Alpaca API keys (`ALPACA_PAPER_KEY` / `ALPACA_PAPER_SECRET` in `.env`) even for `--dry-run` mode, because `AlpacaClient.__init__` performs a health check (`get_account()`).

Key commands (see `README.md` for full list):
- `python main.py --dry-run` — full pipeline, no orders placed
- `python main.py --train-only` — train HMM model and exit
- `python main.py --backtest --symbols SPY` — run walk-forward backtest (requires Alpaca data keys for historical bars)

### Gotchas

- The `--backtest` mode also requires Alpaca API keys to fetch historical OHLCV data.
- `flake8` without `--exclude=venv` will scan the entire virtual environment and take >90 seconds. Always exclude `venv/`.
- Tests may emit `DeprecationWarning` for legacy executor imports — this is expected and non-blocking.
