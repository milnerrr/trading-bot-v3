import os
from typing import Any, Dict, Optional

from dotenv import load_dotenv
from alpaca.data.enums import DataFeed

load_dotenv()

# Stock bars: env ALPACA_DATA_FEED=auto|iex|sip (default auto).
# "auto" omits `feed` so Alpaca picks the best feed for your plan (SIP with Algo Trader Plus; IEX on Basic). See market-data FAQ.
# If you have Algo+ and still get SIP errors, set ALPACA_DATA_KEY / ALPACA_DATA_SECRET to the *live* key pair (same user, same plan) while TRADING_MODE=paper.
_ALPACA_FEED = (os.getenv("ALPACA_DATA_FEED") or "auto").strip().lower()
if _ALPACA_FEED in ("auto", "default", "best", ""):
    ALPACA_BARS_FEED: Optional[DataFeed] = None
elif _ALPACA_FEED == "sip":
    ALPACA_BARS_FEED = DataFeed.SIP
elif _ALPACA_FEED == "iex":
    ALPACA_BARS_FEED = DataFeed.IEX
else:
    ALPACA_BARS_FEED = None

# Back-compat: same as ALPACA_BARS_FEED
ALPACA_DATA_FEED: Optional[DataFeed] = ALPACA_BARS_FEED

MODE = os.getenv("TRADING_MODE", "paper")  # "paper" or "live"

ALPACA_KEY    = os.getenv("ALPACA_PAPER_KEY") if MODE == "paper" else os.getenv("ALPACA_LIVE_KEY")
ALPACA_SECRET = os.getenv("ALPACA_PAPER_SECRET") if MODE == "paper" else os.getenv("ALPACA_LIVE_SECRET")

# Market *data* API (bars, etc.): override if your data subscription is visible on a different key pair (e.g. use live keys while paper trading).
ALPACA_DATA_KEY    = (os.getenv("ALPACA_DATA_KEY") or "").strip() or ALPACA_KEY
ALPACA_DATA_SECRET = (os.getenv("ALPACA_DATA_SECRET") or "").strip() or ALPACA_SECRET
BASE_URL      = "https://paper-api.alpaca.markets" if MODE == "paper" else "https://api.alpaca.markets"

ANTHROPIC_KEY = os.getenv("ANTHROPIC_API_KEY")
# FinBERT ambiguous-score fallback; 3.5 Sonnet ids are retired — use a current model id
ANTHROPIC_SENTIMENT_MODEL = (os.getenv("ANTHROPIC_SENTIMENT_MODEL") or "claude-sonnet-4-6").strip()
DISCORD_URL   = os.getenv("DISCORD_WEBHOOK_URL")

# Hugging Face — read token for public models; improves Hub rate limits (FinBERT download/cache)
HF_TOKEN = (os.getenv("HF_TOKEN") or "").strip() or None

# === INSTRUMENT UNIVERSE ===
# WATCHLIST = ["TSLA", "AMZN", "AAPL", "NVDA"]
WATCHLIST = ["TSLA", "NVDA", "AMZN", "AMD", "AAPL", "META", "MSFT", "QQQ", "GOOG"]

# === PER-TICKER STRATEGY SETTINGS ===
# Keys in each ticker config map to:
# - stop_atr_mult / target_atr_mult: ATR-based bracket exit multipliers
# - rsi_long_min / rsi_short_max: RSI filters
# - sentiment_threshold: long threshold (short uses 1-threshold)
# - min_atr: minimum ATR required to trade
# - volume_multiplier: minimum volume vs rolling average
# - position_size_pct: fraction of CAPITAL_USD to deploy
# - signal_confluence: minimum passing signals (see get_confluence_max_slots for slot count)
# - use_talib / talib_confirmation_mode / adx_*: optional TA-Lib confirmation (see signal_engine)
# - trade_directions: allowed directions for this symbol
_USE_SENTIMENT_RAW = (os.getenv("USE_SENTIMENT") or "true").strip().lower()
USE_SENTIMENT = _USE_SENTIMENT_RAW not in ("0", "false", "no", "off")

DEFAULT_CONFIG: Dict[str, Any] = {
    "stop_atr_mult": 1.0,
    "target_atr_mult": 2.0,
    "rsi_long_min": 58,
    "rsi_short_max": 42,
    "sentiment_threshold": 0.60,
    "min_atr": 2.00,
    "volume_multiplier": 1.5,
    "position_size_pct": 0.10,
    "signal_confluence": 5,
    "use_talib": True,
    "talib_confirmation_mode": "adx",
    "adx_period": 14,
    "adx_min": 20.0,
    "trade_directions": ["long", "short"],
}

TICKER_CONFIG: Dict[str, Dict[str, Any]] = {
    "QQQ": {
        "stop_atr_mult": 1.2,
        "target_atr_mult": 2.0,
        "rsi_long_min": 58,
        "rsi_short_max": 42,
        "sentiment_threshold": 0.60,
        "min_atr": 0.70,
        "volume_multiplier": 1.5,
        "position_size_pct": 0.08,
        "signal_confluence": 5,
        "trade_directions": ["long", "short"],
    },
    "AMZN": {
        "stop_atr_mult": 1.2,
        "target_atr_mult": 2.0,
        "rsi_long_min": 58,
        "rsi_short_max": 42,
        "sentiment_threshold": 0.60,
        "min_atr": 0.40,
        "volume_multiplier": 1.5,
        "position_size_pct": 0.08,
        "signal_confluence": 5,
        "trade_directions": ["long", "short"],
    },
    "TSLA": {
        "stop_atr_mult": 1.2,
        "target_atr_mult": 2.0,
        "rsi_long_min": 58,
        "rsi_short_max": 42,
        "sentiment_threshold": 0.60,
        "min_atr": 1.20,
        "volume_multiplier": 1.5,
        "position_size_pct": 0.08,
        "signal_confluence": 5,
        "trade_directions": ["long", "short"],
    },
    "META": {
        "stop_atr_mult": 1.2,
        "target_atr_mult": 2.0,
        "rsi_long_min": 58,
        "rsi_short_max": 42,
        "sentiment_threshold": 0.60,
        "min_atr": 1.00,
        "volume_multiplier": 1.5,
        "position_size_pct": 0.08,
        "signal_confluence": 5,
        "trade_directions": ["long", "short"],
    },
    "NVDA": {
        "stop_atr_mult": 2.0,        
        "target_atr_mult": 4.0,      
        "rsi_long_min": 55,          
        "rsi_short_max": 45,         
        "sentiment_threshold": 0.60, 
        "min_atr": 0.0,             
        "volume_multiplier": 1.5,    
        "position_size_pct": 0.06,   
        "signal_confluence": 5,      
        "trade_directions": ["long", "short"]
    },
    "AAPL": {
        "stop_atr_mult": 1.2,
        "target_atr_mult": 2.0,
        "rsi_long_min": 58,
        "rsi_short_max": 42,
        "sentiment_threshold": 0.60,
        "min_atr": 0.40,
        "volume_multiplier": 1.5,
        "position_size_pct": 0.08,
        "signal_confluence": 5,
        "trade_directions": ["long", "short"],
    },
    "GOOG": {
        "stop_atr_mult": 1.2,
        "target_atr_mult": 2.0,
        "rsi_long_min": 58,
        "rsi_short_max": 42,
        "sentiment_threshold": 0.60,
        "min_atr": 0.50,
        "volume_multiplier": 1.5,
        "position_size_pct": 0.08,
        "signal_confluence": 5,
        "trade_directions": ["long", "short"],
    },
    "MSFT": {
        "stop_atr_mult": 1.2,
        "target_atr_mult": 2.0,
        "rsi_long_min": 58,
        "rsi_short_max": 42,
        "sentiment_threshold": 0.60,
        "min_atr": 0.70,
        "volume_multiplier": 1.5,
        "position_size_pct": 0.08,
        "signal_confluence": 5,
        "trade_directions": ["long", "short"],
    },
    "AMD": {
        "stop_atr_mult": 1.2,
        "target_atr_mult": 2.0,
        "rsi_long_min": 58,
        "rsi_short_max": 42,
        "sentiment_threshold": 0.60,
        "min_atr": 0.70,
        "volume_multiplier": 1.5,
        "position_size_pct": 0.08,
        "signal_confluence": 5,
        "trade_directions": ["long", "short"],
    },
}


def get_ticker_config(symbol: Optional[str]) -> Dict[str, Any]:
    """Return merged config for symbol (defaults + per-ticker overrides)."""
    if not symbol:
        return dict(DEFAULT_CONFIG)
    merged = dict(DEFAULT_CONFIG)
    merged.update(TICKER_CONFIG.get(str(symbol).upper(), {}))
    return merged


def get_config_value(symbol: Optional[str], key: str) -> Any:
    """Get a single config value with symbol override fallback."""
    cfg = get_ticker_config(symbol)
    return cfg[key]


def get_allowed_trade_directions(symbol: Optional[str]) -> list[str]:
    return list(get_config_value(symbol, "trade_directions"))


def get_signal_confluence(symbol: Optional[str]) -> int:
    if not symbol:
        return int(SIGNAL_CONFLUENCE)
    return int(get_config_value(symbol, "signal_confluence"))


def get_confluence_max_slots(symbol: Optional[str]) -> int:
    """How many confluence checks apply (5 base; +1 when TA-Lib ADX confirmation is active).

    When ``USE_SENTIMENT`` is false, the sentiment slot is omitted (one fewer check).
    """
    n = 5
    if bool(get_config_value(symbol, "use_talib")):
        mode = str(get_config_value(symbol, "talib_confirmation_mode")).strip().lower()
        if mode == "adx":
            n = 6
    if not USE_SENTIMENT:
        n -= 1
    return n


def get_stop_atr_mult(symbol: Optional[str]) -> float:
    return float(get_config_value(symbol, "stop_atr_mult"))


def get_target_atr_mult(symbol: Optional[str]) -> float:
    return float(get_config_value(symbol, "target_atr_mult"))


def get_min_atr(symbol: Optional[str]) -> float:
    return float(get_config_value(symbol, "min_atr"))


def get_position_size_pct(symbol: Optional[str]) -> float:
    return float(get_config_value(symbol, "position_size_pct"))

# === RISK PARAMETERS ===
CAPITAL_USD               = 1000
MAX_POSITION_SIZE         = 0.05   # Max 5% of capital per trade
MAX_DAILY_LOSS_PCT        = 0.03   # Kill switch: halt if day P&L hits -3%
MAX_TRADES_PER_DAY        = 10     # Cap on entries per session (open trades count)
CONSECUTIVE_LOSS_LIMIT   = 3      # Pause 30 mins after 3 losses in a row
EOD_CLOSE_BUFFER_MIN      = 15     # Close all positions 15 min before market close

# === SIGNAL THRESHOLDS ===
MIN_VOLUME_MULTIPLIER = float(DEFAULT_CONFIG["volume_multiplier"])
MIN_ATR              = float(DEFAULT_CONFIG["min_atr"])
RSI_LONG_MIN         = int(DEFAULT_CONFIG["rsi_long_min"])
RSI_SHORT_MAX        = int(DEFAULT_CONFIG["rsi_short_max"])
SENTIMENT_THRESHOLD  = float(DEFAULT_CONFIG["sentiment_threshold"])
# Neutral score: live ``sentiment.get_sentiment`` uses this when no news; backtest fallback must match.
SENTIMENT_NEUTRAL_SCORE = 0.5

# Live sentiment: per-article SQLite cache (URL-hash key), rolling window by published_at (see sentiment.py)
SENTIMENT_ARTICLE_CACHE_TTL_HOURS = float(os.getenv("SENTIMENT_ARTICLE_CACHE_TTL_HOURS") or "48")
SENTIMENT_ROLLING_WINDOW_HOURS = float(os.getenv("SENTIMENT_ROLLING_WINDOW_HOURS") or "8")
_repo_dir = os.path.dirname(os.path.abspath(__file__))
_DEFAULT_SENTIMENT_ARTICLE_CACHE = os.path.join(_repo_dir, "data", "sentiment_article_cache.sqlite")
SENTIMENT_ARTICLE_CACHE_PATH = (os.getenv("SENTIMENT_ARTICLE_CACHE_PATH") or "").strip() or _DEFAULT_SENTIMENT_ARTICLE_CACHE
SENTIMENT_CACHE_FLUSH_INTERVAL_SEC = float(os.getenv("SENTIMENT_CACHE_FLUSH_INTERVAL_SEC") or "30")
SIGNAL_CONFLUENCE    = int(DEFAULT_CONFIG["signal_confluence"])
USE_TALIB            = bool(DEFAULT_CONFIG["use_talib"])
TALIB_CONFIRMATION_MODE = str(DEFAULT_CONFIG["talib_confirmation_mode"])
ADX_PERIOD           = int(DEFAULT_CONFIG["adx_period"])
ADX_MIN              = float(DEFAULT_CONFIG["adx_min"])

# --- BACKTEST DIAGNOSTICS (see backtest_diagnostics / backtester) ---
_BACKTEST_VERBOSE = (os.getenv("BACKTEST_VERBOSE_SIGNALS") or "true").strip().lower()
BACKTEST_VERBOSE_SIGNALS = _BACKTEST_VERBOSE in ("1", "true", "yes", "on")
BACKTEST_VERBOSE_MAX_ROWS_PER_TICKER = int(os.getenv("BACKTEST_VERBOSE_MAX_ROWS_PER_TICKER") or "200")
# Historical sentiment uses FinBERT/cache like live; Claude is off by default (very slow over many bars).
_BT_CLAUDE = (os.getenv("BACKTEST_SENTIMENT_USE_CLAUDE") or "false").strip().lower()
BACKTEST_SENTIMENT_USE_CLAUDE = _BT_CLAUDE in ("1", "true", "yes", "on")
_LIVE_VERBOSE = (os.getenv("LIVE_VERBOSE_SIGNALS") or "false").strip().lower()
LIVE_VERBOSE_SIGNALS = _LIVE_VERBOSE in ("1", "true", "yes", "on")
LIVE_VERBOSE_MAX_ROWS_PER_SESSION = int(os.getenv("LIVE_VERBOSE_MAX_ROWS_PER_SESSION") or "500")

# Trend filter: price must be on the correct side of this EMA (see signal_engine)
TREND_FILTER_ENABLED = True
TREND_FILTER_EMA     = 50

# Conviction tiers: fraction of CAPITAL_USD (aligned to full vs near-max confluence)
POSITION_SIZE_CONFLUENCE_FULL = 0.05   # confidence == total_slots
POSITION_SIZE_CONFLUENCE_NEAR = 0.03   # confidence == total_slots - 1
SENTIMENT_SIZE_BONUS_THRESHOLD = 0.75
SENTIMENT_SIZE_BONUS_PCT = 0.01       # additive when sentiment above threshold

# Ranker composite score (additive terms; optionally weight)
CONVICTION_SCORE_MIN = float(os.getenv("CONVICTION_SCORE_MIN") or "5.5")
VOL_RATIO_SCORE_CAP = float(os.getenv("VOL_RATIO_SCORE_CAP") or "3.0")
REF_ATR_FLOOR = float(os.getenv("REF_ATR_FLOOR") or "0.01")
SCORE_WEIGHT_CONFLUENCE = float(os.getenv("SCORE_WEIGHT_CONFLUENCE") or "1.0")
SCORE_WEIGHT_SENTIMENT = float(os.getenv("SCORE_WEIGHT_SENTIMENT") or "1.0")
SCORE_WEIGHT_ATR_ADJ_R = float(os.getenv("SCORE_WEIGHT_ATR_ADJ_R") or "1.0")
SCORE_WEIGHT_VOLUME_RATIO = float(os.getenv("SCORE_WEIGHT_VOLUME_RATIO") or "1.0")

# 1-minute opportunity rotation (only into symbols we are flat on)
ROTATION_EDGE_MULT = float(os.getenv("ROTATION_EDGE_MULT") or "1.30")
WEAKENING_SCORE_RATIO = float(os.getenv("WEAKENING_SCORE_RATIO") or "0.90")
ROTATION_COOLDOWN_SEC = float(os.getenv("ROTATION_COOLDOWN_SEC") or "55.0")

# === ATR-BASED EXITS ===
STOP_LOSS_ATR_MULT   = float(DEFAULT_CONFIG["stop_atr_mult"])
TAKE_PROFIT_ATR_MULT = float(DEFAULT_CONFIG["target_atr_mult"])
