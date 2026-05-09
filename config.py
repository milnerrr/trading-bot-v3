"""Application configuration: Alpaca credentials, market-regime sections, transitional execution shims."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Any, List, Optional

from dotenv import load_dotenv
from alpaca.data.enums import DataFeed

load_dotenv()

# --- Alpaca data feed (bars) -------------------------------------------------
# Env ALPACA_DATA_FEED=auto|iex|sip (default auto).
_ALPACA_FEED = (os.getenv("ALPACA_DATA_FEED") or "auto").strip().lower()
if _ALPACA_FEED in ("auto", "default", "best", ""):
    ALPACA_BARS_FEED: Optional[DataFeed] = None
elif _ALPACA_FEED == "sip":
    ALPACA_BARS_FEED = DataFeed.SIP
elif _ALPACA_FEED == "iex":
    ALPACA_BARS_FEED = DataFeed.IEX
else:
    ALPACA_BARS_FEED = None

ALPACA_DATA_FEED: Optional[DataFeed] = ALPACA_BARS_FEED

# --- Trading mode & API keys -------------------------------------------------
MODE = os.getenv("TRADING_MODE", "paper")  # "paper" or "live"

ALPACA_KEY = os.getenv("ALPACA_PAPER_KEY") if MODE == "paper" else os.getenv("ALPACA_LIVE_KEY")
ALPACA_SECRET = os.getenv("ALPACA_PAPER_SECRET") if MODE == "paper" else os.getenv("ALPACA_LIVE_SECRET")

ALPACA_DATA_KEY = (os.getenv("ALPACA_DATA_KEY") or "").strip() or ALPACA_KEY
ALPACA_DATA_SECRET = (os.getenv("ALPACA_DATA_SECRET") or "").strip() or ALPACA_SECRET

BASE_URL = "https://paper-api.alpaca.markets/v2" if MODE == "paper" else "https://api.alpaca.markets"

DISCORD_URL = os.getenv("DISCORD_WEBHOOK_URL")


# === Broker ==================================================================
@dataclass
class BrokerConfig:
    """Universe and bar timeframe. Paper vs live is controlled by env ``TRADING_MODE`` (``MODE``);
    ``paper`` mirrors that for readability in logs and dashboards only."""

    timeframe: str = "1Day"
    symbols: List[str] = field(
        default_factory=lambda: [
            "SPY",
            "QQQ",
            "AAPL",
            "MSFT",
            "AMZN",
            "GOOGL",
            "NVDA",
            "META",
            "TSLA",
            "AMD",
        ]
    )
    paper: bool = True


BROKER = BrokerConfig()
BROKER.paper = MODE == "paper"

# Back-compat: legacy name for the tradable universe
WATCHLIST: List[str] = BROKER.symbols


# === HMM (market regime) ======================================================
@dataclass
class HMMConfig:
    # Model search / training (daily bars)
    n_candidates: List[int] = field(default_factory=lambda: [3, 4, 5, 6, 7])
    n_init: int = 10
    covariance_type: str = "full"
    # Minimum history to fit HMM (~2 trading years); feature pipeline needs additional warmup
    min_model_train_bars: int = 504
    # Feature standardisation window (calendar days ~ trading days)
    feature_zscore_window: int = 252
    # Expanding-window refit cadence (bars)
    retrain_interval_bars: int = 126
    # During unconfirmed transition: multiply sizes by this (keep prior regime label)
    transition_uncertainty_size_mult: float = 0.75
    # Persisted artefact directory (resolved under repo root by hmm_engine)
    model_dir: str = "data/models"
    # Legacy/general minimum bars reference (panels, screens)
    min_train_bars: int = 252
    stability_bars: int = 3
    flicker_window: int = 20
    flicker_threshold: int = 4
    min_confidence: float = 0.55


HMM = HMMConfig()


# === Strategy (regime → exposure) =============================================
@dataclass
class StrategyConfig:
    low_vol_allocation: float = 0.95
    mid_vol_allocation_trend: float = 0.95
    mid_vol_allocation_no_trend: float = 0.60
    high_vol_allocation: float = 0.60
    low_vol_leverage: float = 1.25
    rebalance_threshold: float = 0.10
    uncertainty_size_mult: float = 0.50


STRATEGY = StrategyConfig()


# === Risk ====================================================================
@dataclass
class RiskConfig:
    max_risk_per_trade: float = 0.01
    max_exposure: float = 0.80
    max_leverage: float = 1.25
    default_leverage: float = 1.0
    max_single_position: float = 0.15
    max_sector_exposure: float = 0.30
    max_concurrent: int = 5
    max_daily_trades: int = 20
    min_cash_buffer: float = 0.20
    min_position_usd: float = 20.0
    max_bid_ask_spread_pct: float = 0.005
    duplicate_signal_window_seconds: int = 60
    correlation_reduce: float = 0.70
    correlation_reject: float = 0.85
    correlation_size_reduction_mult: float = 0.50
    overnight_gap_risk_mult: float = 3.0
    overnight_gap_risk_cap: float = 0.02
    daily_dd_reduce: float = 0.02
    daily_dd_halt: float = 0.03
    weekly_dd_reduce: float = 0.05
    weekly_dd_halt: float = 0.07
    max_dd_from_peak: float = 0.10
    # Preserved from prior bot: consecutive-loss cooldown (not part of original regime spec)
    consecutive_loss_limit: int = 3
    consecutive_loss_cooldown_minutes: int = 30


RISK = RiskConfig()


# === Backtest / sizing capital (single source for scaffold) ===================
@dataclass
class BacktestConfig:
    slippage_pct: float = 0.0005
    initial_capital: float = 100_000.0
    train_window: int = 252
    test_window: int = 126
    step_size: int = 126
    risk_free_rate: float = 0.045


BACKTEST = BacktestConfig()


# === Monitoring ===============================================================
@dataclass
class MonitoringConfig:
    dashboard_refresh_seconds: int = 5
    alert_rate_limit_minutes: int = 15
    # Regime evaluation stub interval (live loop); align with former 5-minute signal cadence
    regime_eval_interval_minutes: int = 5


MONITORING = MonitoringConfig()


# === Session timing (cron jobs in main still use fixed ET times) =============
EOD_CLOSE_BUFFER_MIN = 15


# === Execution (transitional until regime defines exits) =====================
@dataclass
class ExecutionConfig:
    """ATR bracket defaults for :class:`order_executor.OrderExecutor` until regime logic supplies exits."""

    default_stop_atr_mult: float = 1.0
    default_take_profit_atr_mult: float = 2.0


EXECUTION = ExecutionConfig()


# --- Flat names used by position_manager / order_executor / notifier -----------
CAPITAL_USD = int(BACKTEST.initial_capital)
MAX_TRADES_PER_DAY = RISK.max_daily_trades
MAX_DAILY_LOSS_PCT = RISK.daily_dd_halt
CONSECUTIVE_LOSS_LIMIT = RISK.consecutive_loss_limit
MAX_POSITION_SIZE = RISK.max_single_position

STOP_LOSS_ATR_MULT = EXECUTION.default_stop_atr_mult
TAKE_PROFIT_ATR_MULT = EXECUTION.default_take_profit_atr_mult


def get_position_size_pct(symbol: Optional[str]) -> float:
    """Fraction of ``CAPITAL_USD`` for a new position (regime-agnostic stub: cap per single name)."""
    _ = symbol
    return float(RISK.max_single_position)


def get_stop_atr_mult(symbol: Optional[str]) -> float:
    _ = symbol
    return float(EXECUTION.default_stop_atr_mult)


def get_target_atr_mult(symbol: Optional[str]) -> float:
    _ = symbol
    return float(EXECUTION.default_take_profit_atr_mult)


def get_ticker_config(symbol: Optional[str]) -> Dict[str, Any]:
    """Legacy hook; returns minimal dict for any code still expecting per-ticker maps."""
    _ = symbol
    return {
        "position_size_pct": RISK.max_single_position,
        "stop_atr_mult": EXECUTION.default_stop_atr_mult,
        "target_atr_mult": EXECUTION.default_take_profit_atr_mult,
    }
