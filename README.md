# Trading Bot v3

**Crypto intraday (BTC/USD):** see **[docs/INTRADAY_ARCHITECTURE.md](docs/INTRADAY_ARCHITECTURE.md)** for FastRegime, VWAP MR, EMA momentum, discrete backtest, and the `Signal → RiskManager → BrokerOrderExecutor → BrokerPositionManager` pipeline. Set `ASSET_MARKET=crypto` in `.env`.

Production-oriented **US equities** bot: **Alpaca** execution, **Gaussian HMM** volatility regimes (`hmm_engine.py`), **`StrategyOrchestrator`** allocation signals (`core/regime_strategies.py`), **`RiskManager`** + **`CircuitBreaker`** (`risk_manager.py`), and a **websocket-driven** runtime in **`main.py`** (`TradingSystem`: 5-minute bars and quotes via **`data/market_data.py`** / **`MarketDataClient`** for **strategy** inputs; **HMM** features are **daily**, aligned with training — bar queue event loop, not an APScheduler-based live loop). Legacy FinBERT / sentiment / confluence code is **archived** under [`archive/legacy_pre_regime/`](archive/legacy_pre_regime/) and is not the live path.

## Stack

- **Broker / data:** Alpaca (`alpaca-py`), paper or live via **`TRADING_MODE`** and `.env` keys; optional **`ALPACA_DATA_FEED`** and data-key overrides per **`.env.example`**
- **Regime:** Train/load **`data/models/volatility_hmm.pkl`** (plus **`volatility_hmm.meta.json`** after training), **daily** features only for HMM inference so training and live paths match. The model is fit on a **single macro proxy** symbol (`config.HMM.training_symbol`, default **SPY**); that regime label is shared across the full `BROKER.symbols` watchlist unless you add per-symbol engines later. Online updates from **`data/feature_engineering.py`**
- **Risk:** Drawdown tiers, position limits, **`validate_signal`** — see **`config.RISK`**
- **Execution:** **`broker/order_executor.py`** (limit-first entry, optional market retry; bracket and stop helpers)
- **Positions:** **`broker/position_manager.py`** (startup sync, trade stream)
- **Telemetry:** SQLite journal (`logger.py` → **`data/trades.db`**), **`monitoring/`** (structured logs, optional **`EventNotifier`**, **`dashboard_state.json`**). The **`bot.assessment`** logger (`assessment_logger` in **`main.py`**) records high-level approve/reject decisions alongside the main file logs.
- **Backtest CLI:** **`python main.py --backtest`** → walk-forward / stress / compare flags

## Setup

```bash
git clone https://github.com/milnerrr/trading-bot-v3.git
cd trading-bot-v3

python3 -m venv venv
source venv/bin/activate

pip install -r requirements.txt

cp .env.example .env
# Edit .env: Alpaca keys, DISCORD_WEBHOOK_URL, TRADING_MODE, optional ALPACA_DATA_FEED / monitoring vars

python main.py
```

Use **`python main.py --dry-run`** for a full pipeline without orders, **`--train-only`** to fit and save the HMM and exit, **`--dashboard`** for extra dashboard logging, and **`--backtest`** (with **`--compare`** / **`--stress-test`** as needed) for offline runs. Optional UI: **`streamlit run monitoring/streamlit_app.py`** (expects **`data/monitoring/dashboard_state.json`** from a running bot).

## Project brief

See **`trading-bot-brief-claude-updated.md`** for architecture, file map, and operational notes. **`config.py`** remains the parameter source of truth alongside **`.env.example`**.
