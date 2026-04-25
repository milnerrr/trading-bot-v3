import os
from typing import Optional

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
WATCHLIST = ["TSLA", "NVDA", "AMZN", "AMD", "AAPL", "META", "MSFT", "QQQ", "GOOG"]

# === RISK PARAMETERS ===
CAPITAL_USD               = 1000
MAX_POSITION_SIZE         = 0.05   # Max 5% of capital per trade
MAX_DAILY_LOSS_PCT        = 0.03   # Kill switch: halt if day P&L hits -3%
MAX_TRADES_PER_DAY        = 5      # Cap on round-trips per session (PDT-aware)
CONSECUTIVE_LOSS_LIMIT   = 3      # Pause 30 mins after 3 losses in a row
EOD_CLOSE_BUFFER_MIN      = 15     # Close all positions 15 min before market close

# === PDT GUARD (margin account under $25K) ===
# Hard cap: max 3 day trades in any rolling 5-business-day window
# Update to 999 when: (a) FINRA PDT reform passes SEC approval, OR (b) equity > $25,000 USD
MAX_DAY_TRADES_ROLLING_5_DAYS = 999

# === SIGNAL THRESHOLDS ===
MIN_VOLUME_MULTIPLIER = 1.5
MIN_ATR              = 2.00
RSI_LONG_MIN         = 58
RSI_SHORT_MAX        = 42
SENTIMENT_THRESHOLD  = 0.55
SIGNAL_CONFLUENCE    = 4   # Raised to 4 due to PDT 3-trade cap — only best setups

# Trend filter: price must be on the correct side of this EMA (see signal_engine)
TREND_FILTER_ENABLED = True
TREND_FILTER_EMA     = 50

# Position size by confluence score (fraction of CAPITAL_USD)
POSITION_SIZE_CONFLUENCE_5 = 0.15
POSITION_SIZE_CONFLUENCE_4 = 0.08

# === ATR-BASED EXITS ===
STOP_LOSS_ATR_MULT   = 1.0   # Stop = entry - 1.0x ATR
TAKE_PROFIT_ATR_MULT = 1.5   # Target = entry + 1.5x ATR
