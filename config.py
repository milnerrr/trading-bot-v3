"""Application configuration: Alpaca credentials, market-regime sections, transitional execution shims."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from dotenv import load_dotenv
from alpaca.data.enums import CryptoFeed, DataFeed

load_dotenv()


def _normalize_asset_market_token(raw: Optional[str]) -> str:
    """Map env ``ASSET_MARKET`` to ``equities`` or ``crypto``."""
    s = (raw or "equities").strip().lower()
    if s in ("crypto", "cryptocurrency", "bitcoin", "btc"):
        return "crypto"
    return "equities"


ASSET_MARKET = _normalize_asset_market_token(os.getenv("ASSET_MARKET"))

# Crypto websocket / bar venue (alpaca-py currently exposes US).
_ALP_CRYPTO_FEED = (os.getenv("ALPACA_CRYPTO_FEED") or "us").strip().lower()
ALPACA_CRYPTO_FEED: CryptoFeed = CryptoFeed.US if _ALP_CRYPTO_FEED == "us" else CryptoFeed.US


def is_crypto_market() -> bool:
    return ASSET_MARKET == "crypto"


def is_equities_market() -> bool:
    return ASSET_MARKET == "equities"


# Live: use Alpaca equity clock only for US stocks. Crypto trades 24/7.
USE_EQUITY_SESSION_CLOCK: bool = is_equities_market()
# Bot policy: no short entries on crypto.
CRYPTO_LONG_ONLY: bool = is_crypto_market()
# When True, HMM daily bars must follow UTC calendar days (Alpaca crypto dailies), not US RTH.
REGIME_DAILY_CLOSES_UTC: bool = is_crypto_market()
# ~24*60/5; used for logging / metadata (validation backtests are heavier per calendar day than US RTH equities).
BACKTEST_CRYPTO_5M_BARS_PER_CALENDAR_DAY: int = 288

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

# Operator-facing knobs: each dataclass below whose docstring contains **Operator levers**
# lists tunable fields and what they do in one place — prefer editing those defaults there.


# === Broker ==================================================================
@dataclass
class BrokerConfig:
    """Universe and bar timeframe. Paper vs live is controlled by env ``TRADING_MODE`` (``MODE``);
    ``paper`` mirrors that for readability in logs and dashboards only."""

    timeframe: str = "1Day"
    symbols: List[str] = field(
        default_factory=lambda: [
            "SPY",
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
    """HMM training and live inference must use the same bar timeframe (see ``training_timeframe``).

    Operator levers (uncertainty / regime stability — see strategy assessment §2.3):
      retrain_interval_bars — Expanding-window refit cadence; each refit rebuilds vol-rank → strategy mapping.
      transition_uncertainty_size_mult — Haircut during unconfirmed transition; compounds with
          STRATEGY.orchestrator_uncertainty.uncertainty_size_mult when flickering (Hamilton / Ang–Timmermann).
      stability_bars — Bars of confirmation before a regime change is treated as real.
      flicker_window — Bars used to count regime switches for flicker detection.
      flicker_threshold — Switch count above which flicker fires (lower → trips sooner).
      min_confidence — Posterior below this triggers orchestrator uncertainty sizing (with flicker).
    """

    # Model search / training — must match ``training_timeframe`` used for ``update_online`` features
    training_timeframe: str = "1Day"
    # Macro regime proxy symbol (independent of full ``BROKER.symbols`` watchlist order).
    # With ``ASSET_MARKET=crypto``, use Alpaca **crypto daily** bars (UTC calendar days), not US equity sessions.
    training_symbol: str = "SPY"
    # ``full`` = all engineered columns; ``gaussian_subset`` drops bounded/skewed inputs (see brief)
    feature_engine_mode: str = "full"
    n_candidates: List[int] = field(default_factory=lambda: [3, 4, 5, 6, 7])
    n_init: int = 10
    covariance_type: str = "full"
    # Minimum history to fit HMM (~2 trading years); feature pipeline needs additional warmup
    min_model_train_bars: int = 504
    # Feature standardisation window (calendar days ~ trading days)
    feature_zscore_window: int = 252
    retrain_interval_bars: int = 126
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


# === Strategy (regime → exposure) — nested groups =============================
@dataclass
class RegimeRoutingConfig:
    """Vol-rank tertiles and semantic label overrides.

    Operator levers:
      defensive_label_set — Force high-vol/defensive strategy regardless of vol-rank mapping.
      crash_label_set — Also apply allocation.crash_allocation cap (subset of defensive labels).
      low_vol_rank_max — Normalised vol-rank position ≤ this maps to low-vol strategy (tertile boundary).
      high_vol_rank_min — Normalised vol-rank position ≥ this maps to high-vol strategy.
    """

    defensive_label_set: Tuple[str, ...] = ("CRASH", "STRONG_BEAR", "BEAR")
    crash_label_set: Tuple[str, ...] = ("CRASH", "STRONG_BEAR")
    low_vol_rank_max: float = 0.33
    high_vol_rank_min: float = 0.67
    reentry_cooldown_bars: int = 288


@dataclass
class IndicatorConfig:
    """Bar indicators for signals and stops.

    Operator levers:
      ema_window — EMA span for trend filter and stop anchors (Faber-style horizon).
      atr_window — ATR span for entry-stop distances (and aligned with live trailing ATR when desired).
      min_ohlcv_bars — Minimum rows before emitting a signal (EMA warmup + buffer).
    """

    ema_window: int = 50
    atr_window: int = 14
    min_ohlcv_bars: int = 55


@dataclass
class BucketStopConfig:
    """Entry stop distances as ATR multiples per vol bucket (not trailing exits — see EXECUTION).

    Operator levers:
      low_vol_stop_price_atr_mult — Low vol: leg from price = px − k·ATR.
      low_vol_stop_ema_atr_mult — Low vol: leg from EMA = EMA − k·ATR; stop = max of the two legs.
      mid_vol_stop_ema_atr_mult — Mid vol: stop = EMA − k·ATR.
      high_vol_stop_ema_atr_mult — High vol: stop = EMA − k·ATR.
    """

    low_vol_stop_price_atr_mult: float = 3.0
    low_vol_stop_ema_atr_mult: float = 0.5
    mid_vol_stop_ema_atr_mult: float = 0.5
    high_vol_stop_ema_atr_mult: float = 1.0


@dataclass
class AllocationConfig:
    """Regime-aware allocation ladder (Ang & Bekaert; Kritzman et al.; mid trend ≈ Faber GTAA-style filter).

    Operator levers:
      low_vol_allocation — Target in calmest vol third (CAGR vs mis-label risk).
      mid_vol_allocation_trend — Mid vol when price > EMA (trend intact).
      mid_vol_allocation_no_trend — Mid vol when trend weak (chop / whipsaw trade-off).
      high_vol_allocation — Highest vol third (rebound capture vs drawdown).
      crash_allocation — Cap when label is in crash_label_set (tail vs optionality).
    """

    low_vol_allocation: float = 0.95
    mid_vol_allocation_trend: float = 0.85
    mid_vol_allocation_no_trend: float = 0.55
    high_vol_allocation: float = 0.40
    crash_allocation: float = 0.20


@dataclass
class LeveragePolicyConfig:
    """Low-vol leverage gate (Daniel & Moskowitz; Moreira & Muir vol-managed portfolios).

    Operator levers:
      low_vol_leverage — Requested leverage in low-vol bucket (capped by RISK.max_leverage).
      allow_low_vol_leverage — Hard gate: False clamps leverage to 1× regardless of low_vol_leverage.
      leverage_min_confidence — Minimum posterior before >1× can apply.
    """

    low_vol_leverage: float = 1.0
    allow_low_vol_leverage: bool = False
    leverage_min_confidence: float = 0.75


@dataclass
class ShockDetectorConfig:
    """Raw-bar circuit breaker (vol-jump + crash-bar style triggers); independent of HMM label.

    Operator levers:
      shock_defensive_cap — Position cap when shock fires; overlay forces leverage 1.0.
      shock_return_threshold — Single-bar close-to-close return (e.g. −2.5%).
      shock_range_threshold — (high−low)/close spike.
      shock_vol_ratio_threshold — short_std / long_std vol-jump proxy (BTZ-style).
      shock_vol_window_short — Numerator window for vol ratio.
      shock_vol_window_long — Denominator window for vol ratio.
    """

    shock_defensive_cap: float = 0.50
    shock_return_threshold: float = -0.025
    shock_range_threshold: float = 0.04
    shock_vol_ratio_threshold: float = 1.75
    shock_vol_window_short: int = 5
    shock_vol_window_long: int = 20


@dataclass
class RebalanceConfig:
    """Turnover control vs tracking error (Markowitz / Davis–Norman inaction region).

    Operator levers:
      rebalance_threshold — If |target−current| ≤ threshold, signal is FLAT (no trade).
    """

    rebalance_threshold: float = 0.10


@dataclass
class OrchestratorUncertaintyConfig:
    """Sizing when flickering or below HMM.min_confidence (layers after HMM transition mult).

    Operator levers:
      uncertainty_size_mult — Extra halving on orchestrator path (Ang & Timmermann boundary mitigation).
    """

    uncertainty_size_mult: float = 0.50


@dataclass
class RegimeAllocationCapConfig:
    """Hard ceiling on target allocation per regime label, applied after strategy + overlays.

    The cap never increases allocation — if the strategy is already below the cap (or zero
    on explicit exit), the cap is a no-op. Bull / strong-bull regimes default to no cap
    (sentinel ``None``) so the strategy ladder is preserved unless explicitly tightened.

    Defaults are asset-aware (crypto is more volatile than equities); see
    ``_apply_crypto_preset``. Values are fractions (0.0 — 1.0).

    Operator levers:
      crash_cap / strong_bear_cap / bear_cap / weak_bear_cap / neutral_cap /
      weak_bull_cap / bull_cap / strong_bull_cap / euphoria_cap — per-label ceilings.
      Set to ``None`` to disable the cap for that label.
    """

    # Equities defaults (overridden in crypto preset below).
    crash_cap: Optional[float] = 0.00
    strong_bear_cap: Optional[float] = 0.10
    bear_cap: Optional[float] = 0.35
    weak_bear_cap: Optional[float] = 0.50
    neutral_cap: Optional[float] = 0.65
    weak_bull_cap: Optional[float] = None
    bull_cap: Optional[float] = None
    strong_bull_cap: Optional[float] = None
    euphoria_cap: Optional[float] = 0.75

    def cap_for_label(self, label: Optional[str]) -> Optional[float]:
        """Return the cap for a regime label (case-insensitive), or ``None`` if uncapped."""
        if not label:
            return None
        key = str(label).strip().upper()
        return {
            "CRASH": self.crash_cap,
            "STRONG_BEAR": self.strong_bear_cap,
            "BEAR": self.bear_cap,
            "WEAK_BEAR": self.weak_bear_cap,
            "NEUTRAL": self.neutral_cap,
            "WEAK_BULL": self.weak_bull_cap,
            "BULL": self.bull_cap,
            "STRONG_BULL": self.strong_bull_cap,
            "EUPHORIA": self.euphoria_cap,
        }.get(key)


@dataclass
class EntryModeConfig:
    """Entry timing inside permitted regimes (long-only crypto: bull/neutral).

    Operator levers:
      mode — "breakout" (signal-tick entry; legacy) or "dip" (intraday pullback entry).
      dip_atr_mult — Required pullback from rolling high in 5m ATR units before dip fires.
      dip_lookback_bars — Bars over which the rolling high is computed (288 = 24h on 5m).
      dip_allowed_regimes — Macro labels where dip entries are allowed (case-insensitive).
      dip_require_daily_trend — Require px > daily EMA50 before a dip entry fires.
    """

    mode: str = "dip"
    dip_atr_mult: float = 1.5
    dip_lookback_bars: int = 288
    dip_allowed_regimes: Tuple[str, ...] = (
        "WEAK_BULL",
        "BULL",
        "STRONG_BULL",
        "EUPHORIA",
    )
    dip_require_daily_trend: bool = True


@dataclass
class StrategyConfig:
    """Vol-bucket overlay on HMM: see nested dataclass docstrings for operator levers per section."""

    regime_routing: RegimeRoutingConfig = field(default_factory=RegimeRoutingConfig)
    indicators: IndicatorConfig = field(default_factory=IndicatorConfig)
    bucket_stops: BucketStopConfig = field(default_factory=BucketStopConfig)
    allocation: AllocationConfig = field(default_factory=AllocationConfig)
    leverage: LeveragePolicyConfig = field(default_factory=LeveragePolicyConfig)
    shock: ShockDetectorConfig = field(default_factory=ShockDetectorConfig)
    rebalance: RebalanceConfig = field(default_factory=RebalanceConfig)
    orchestrator_uncertainty: OrchestratorUncertaintyConfig = field(default_factory=OrchestratorUncertaintyConfig)
    regime_allocation_cap: RegimeAllocationCapConfig = field(default_factory=RegimeAllocationCapConfig)
    entry_mode: EntryModeConfig = field(default_factory=EntryModeConfig)


STRATEGY = StrategyConfig()


# === Intraday crypto strategies ==============================================
@dataclass
class VWAPMRConfig:
    enabled: bool = True
    z_window: int = 20
    zscore_entry: float = -2.0
    zscore_exit: float = -0.5
    adx_max: float = 20.0
    atr_pause_multiple: float = 2.0
    atr_stop_multiple: float = 2.0
    tp_mode: str = "vwap"
    fixed_tp_atr_multiple: float = 1.0
    allow_bear_bounce: bool = True
    position_size_pct: float = 0.03
    cooldown_bars_after_stop: int = 12

    @property
    def z_entry(self) -> float:
        return float(self.zscore_entry)

    @z_entry.setter
    def z_entry(self, value: float) -> None:
        self.zscore_entry = float(value)

    @property
    def atr_pause_mult(self) -> float:
        return float(self.atr_pause_multiple)

    @atr_pause_mult.setter
    def atr_pause_mult(self, value: float) -> None:
        self.atr_pause_multiple = float(value)

    @property
    def stop_atr_mult(self) -> float:
        return float(self.atr_stop_multiple)

    @stop_atr_mult.setter
    def stop_atr_mult(self, value: float) -> None:
        self.atr_stop_multiple = float(value)


@dataclass
class EMAMomentumConfig:
    enabled: bool = True
    ema_fast: int = 9
    ema_slow: int = 21
    ema_trend: int = 50
    adx_min: float = 25.0
    volume_multiple: float = 1.5
    volume_lookback: int = 5
    atr_stop_multiple: float = 1.0
    atr_tp_multiple: float = 1.0
    bear_bounce_atr_multiple: float = 1.0
    allow_bear_bounce: bool = True
    position_size_pct: float = 0.03
    cooldown_bars_after_stop: int = 6

    @property
    def volume_mult(self) -> float:
        return float(self.volume_multiple)

    @volume_mult.setter
    def volume_mult(self, value: float) -> None:
        self.volume_multiple = float(value)

    @property
    def stop_atr_mult(self) -> float:
        return float(self.atr_stop_multiple)

    @stop_atr_mult.setter
    def stop_atr_mult(self, value: float) -> None:
        self.atr_stop_multiple = float(value)

    @property
    def tp_atr_mult(self) -> float:
        return float(self.atr_tp_multiple)

    @tp_atr_mult.setter
    def tp_atr_mult(self, value: float) -> None:
        self.atr_tp_multiple = float(value)

    @property
    def bear_bounce_atr_mult(self) -> float:
        return float(self.bear_bounce_atr_multiple)

    @bear_bounce_atr_mult.setter
    def bear_bounce_atr_mult(self, value: float) -> None:
        self.bear_bounce_atr_multiple = float(value)


@dataclass
class BBKeltnerSqueezeConfig:
    enabled: bool = True
    bb_period: int = 20
    bb_stddev: float = 2.0
    kc_period: int = 20
    kc_atr_period: int = 20
    kc_atr_multiple: float = 1.5
    rsi_period: int = 14
    rsi_min: float = 50.0
    volume_lookback: int = 10
    volume_multiple: float = 2.0
    min_atr_pct: float = 0.001
    atr_stop_multiple: float = 1.5
    atr_tp_multiple: float = 2.0
    position_size_pct: float = 0.03
    cooldown_bars_after_stop: int = 12
    max_hold_bars: int = 48
    allowed_regimes: Tuple[str, ...] = ("BullTrend", "VolatileTransition")
    require_close_above_prior_high: bool = False
    require_bb_middle_slope_positive: bool = False
    require_price_above_vwap: bool = False
    use_squeeze_base_stop: bool = False
    enable_trailing_atr: bool = False
    trailing_atr_multiple: float = 1.5
    trail_after_atr_multiple: float = 1.0


@dataclass
class DonchianBreakoutConfig:
    enabled: bool = True
    lookback_bars: int = 48
    use_close_channel: bool = True
    allowed_regimes: Tuple[str, ...] = ("BullTrend", "VolatileTransition")
    trend_filter: str = "vwap_or_ema50"
    volume_lookback: int = 20
    volume_multiple: float = 1.0
    atr_period: int = 14
    atr_mean_period: int = 20
    atr_expansion_min: float = 1.0
    atr_expansion_max: float = 3.0
    confirmation_mode: str = "immediate_close"
    retest_max_bars: int = 6
    stop_mode: str = "atr_stop"
    atr_stop_multiple: float = 1.5
    stop_buffer_atr: float = 0.25
    exit_mode: str = "atr_tp"
    atr_tp_multiple: float = 2.5
    position_size_pct: float = 0.03
    enable_trailing_atr: bool = False
    trailing_atr_multiple: float = 1.5
    trail_after_atr_multiple: float = 1.0
    max_hold_bars: int = 96
    cooldown_bars_after_stop: int = 12


@dataclass
class IntradayConfig:
    use_intraday_orchestrator: bool = False
    default_strategy_mode: str = "orchestrated"
    enabled_strategies: Tuple[str, ...] = ("ema_momentum", "vwap_mr")
    hmm_defensive_size_mult: float = 0.5
    hmm_min_confidence: float = 0.55
    cooldown_bars_after_stop: int = 12
    same_bar_exit_policy: str = "conservative"
    vwap_mr: VWAPMRConfig = field(default_factory=VWAPMRConfig)
    ema_momentum: EMAMomentumConfig = field(default_factory=EMAMomentumConfig)
    bb_keltner_squeeze: BBKeltnerSqueezeConfig = field(default_factory=BBKeltnerSqueezeConfig)
    donchian_breakout: DonchianBreakoutConfig = field(default_factory=DonchianBreakoutConfig)

    @property
    def bb_squeeze(self) -> BBKeltnerSqueezeConfig:
        return self.bb_keltner_squeeze


INTRADAY = IntradayConfig()


# === Risk ====================================================================
@dataclass
class RiskConfig:
    """Portfolio and sizing guards.

    Operator levers (strategy tuning cross-reference — assessment §2.2 / §2.8):
      max_leverage — Hard ceiling; strategy + execution must stay ≤ this.
      fractional_shares — False floors small intents to integer shares (can zero out small allocations).
      fractional_min_qty — Minimum fractional qty before bot rejects intent.
    """

    max_risk_per_trade: float = 0.01
    max_exposure: float = 0.80
    max_leverage: float = 1.25
    default_leverage: float = 1.0
    max_single_position: float = 0.05
    max_sector_exposure: float = 0.30
    max_concurrent: int = 5
    max_daily_trades: int = 20
    min_cash_buffer: float = 0.20
    min_position_usd: float = 0.05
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
    fractional_shares: bool = True
    fractional_min_qty: float = 0.0001
    crypto_min_notional_usd: float = 10.0
    crypto_qty_precision: int = 9
    crypto_min_trade_increment_by_symbol: Dict[str, float] = field(
        default_factory=lambda: {
            "BTC/USD": 0.0001,
        }
    )
    min_expected_edge_vs_fees: float = 1.5
    use_rolling_24h_daily_halt: bool = True
    crypto_daily_loss_window_hours: int = 24
    grid_max_exposure_pct: float = 0.35


RISK = RiskConfig()


# === Backtest / sizing capital (single source for scaffold) ===================
@dataclass
class BacktestConfig:
    """Walk-forward and simulation defaults.

    Operator levers:
      fractional_shares — Mirror RISK.fractional_shares for backtest realism.
      signal_timeframe — "1Day" (legacy daily-only path) or "5Min" (live-parity path:
          daily HMM + 5-minute strategy signals/execution). Default ``5Min``.
      hmm_timeframe — Always daily today; kept explicit so live and backtest stay
          aligned with ``config.HMM.training_timeframe``.
      intraday_bar_minutes — Width of intraday bars when ``signal_timeframe`` is
          ``5Min`` (used to size fetch windows / synthetic generators in tests).
      mode — Optional backtest mode. ``research`` = fast daily strategy-signal
          path for parameter sweeps (signal_timeframe=1Day). ``validation`` =
          5-minute live-parity path (signal_timeframe=5Min). When set, this
          overrides ``signal_timeframe`` at backtester construction time. The
          live runtime never reads this field.
      cache_enabled — Cache OHLCV fetches on disk by (symbol, timeframe, range,
          feed). Set False to disable, e.g. for debugging fetch issues.
      cache_dir — Where Parquet/CSV cache files live. Created on demand.
      force_refresh_cache — Bypass cache reads and overwrite existing entries.
      signal_eval_interval_minutes — Evaluate strategy signals every N minutes
          in validation mode. Default 5 preserves live parity. Larger values
          (e.g. 15/30/60) run faster but are non-parity (recorded in metadata).
      validation_window_days — When >0 and ``end`` is given, the start is
          back-shifted so only the last N days are simulated in validation
          mode. Daily HMM warmup still uses the full ``start``/``end`` window.
      crypto_suggested_validation_window_days — Hint only (logged when
          ``ASSET_MARKET=crypto`` and ``validation_window_days`` is 0): crypto
          5m validation spans ~288 bars/calendar day vs ~78 for US RTH equity
          session days; windowing keeps runs tractable.
    """

    slippage_pct: float = 0.0005
    # Adds ``slippage_range_mult * (high-low)/close`` at rebalance (stress/gap realism)
    slippage_range_mult: float = 0.25
    initial_capital: float = 2_000.0
    train_window: int = 252
    test_window: int = 126
    step_size: int = 126
    risk_free_rate: float = 0.045
    fractional_shares: bool = True
    # Live-parity intraday backtester knobs (see class docstring)
    signal_timeframe: str = "5Min"
    hmm_timeframe: str = "1Day"
    intraday_bar_minutes: int = 5
    # Mode (research/validation). Empty string = use explicit signal_timeframe.
    mode: str = ""
    # Cache layer for OHLCV downloads (research/validation share the same cache).
    cache_enabled: bool = True
    cache_dir: str = "data/backtest_cache"
    force_refresh_cache: bool = False
    # Signal evaluation cadence (validation default 5 = live parity).
    signal_eval_interval_minutes: int = 5
    # Windowed validation. 0 = simulate the full requested span.
    validation_window_days: int = 0
    crypto_suggested_validation_window_days: int = 14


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
    """Trailing exit ATR distances in live/main (distinct from STRATEGY.bucket_stops entry stops).

    Operator levers:
      default_stop_atr_mult — Default trailing stop as multiple of ATR.
      default_take_profit_atr_mult — Default target distance as multiple of ATR (trailing path).
      atr_mult_low_vol_bucket — Trailing multiplier when vol bucket is low third.
      atr_mult_mid_vol_bucket — Trailing multiplier when vol bucket is middle third.
      atr_mult_high_vol_bucket — Trailing multiplier when vol bucket is high third.
      take_profit_mode — ``off`` (no TP), ``atr`` (entry ± TP_ATR_mult * ATR), or ``rr``
          (R-multiple: entry + rr_multiple * |entry - stop|).
      take_profit_rr_multiple — Reward-to-risk multiple used when mode=``rr``.
      tp_atr_mult_low_vol_bucket — ATR-mode TP multiplier in the low-vol third.
      tp_atr_mult_mid_vol_bucket — ATR-mode TP multiplier in the mid-vol third.
      tp_atr_mult_high_vol_bucket — ATR-mode TP multiplier in the high-vol third.
      crypto_commission_pct — Per-side commission applied to crypto trades in the
          backtester (Alpaca taker tier is ~0.20%; tune as needed).
    """

    default_stop_atr_mult: float = 1.0
    default_take_profit_atr_mult: float = 2.0
    atr_mult_low_vol_bucket: float = 2.5
    atr_mult_mid_vol_bucket: float = 2.0
    atr_mult_high_vol_bucket: float = 1.5
    take_profit_mode: str = "atr"
    take_profit_rr_multiple: float = 2.0
    tp_atr_mult_low_vol_bucket: float = 3.0
    tp_atr_mult_mid_vol_bucket: float = 2.5
    tp_atr_mult_high_vol_bucket: float = 2.0
    crypto_commission_pct: float = 0.0025


EXECUTION = ExecutionConfig()


def _apply_crypto_preset() -> None:
    """When ``ASSET_MARKET=crypto``, point universe + HMM at BTC/USD, widen shocks/stops,
    use a separate model directory, and keep daily regime on **UTC** calendar bars
    (Alpaca crypto dailies — not US equity session days).
    """
    if not is_crypto_market():
        return
    syms = BROKER.symbols
    syms.clear()
    syms.extend(["BTC/USD"])
    HMM.training_symbol = "BTC/USD"
    HMM.model_dir = "data/models/crypto"
    sh = STRATEGY.shock
    sh.shock_return_threshold = -0.04
    sh.shock_range_threshold = 0.06
    sh.shock_vol_ratio_threshold = 2.0
    bs = STRATEGY.bucket_stops
    bs.low_vol_stop_price_atr_mult = 8.0
    bs.low_vol_stop_ema_atr_mult = 3.0
    bs.mid_vol_stop_ema_atr_mult = 3.0
    bs.high_vol_stop_ema_atr_mult = 4.0
    ex = EXECUTION
    ex.default_stop_atr_mult = 2.5
    ex.atr_mult_low_vol_bucket = 5.0
    ex.atr_mult_mid_vol_bucket = 4.0
    ex.atr_mult_high_vol_bucket = 3.0
    ex.tp_atr_mult_low_vol_bucket = 6.0
    ex.tp_atr_mult_mid_vol_bucket = 5.0
    ex.tp_atr_mult_high_vol_bucket = 4.0
    cap = STRATEGY.regime_allocation_cap
    cap.crash_cap = 0.00
    cap.strong_bear_cap = 0.00
    cap.bear_cap = 0.10
    cap.weak_bear_cap = 0.20
    cap.neutral_cap = 0.30
    cap.weak_bull_cap = 0.45
    cap.bull_cap = 0.60
    cap.strong_bull_cap = 0.70
    cap.euphoria_cap = 0.40
    INTRADAY.use_intraday_orchestrator = True


_apply_crypto_preset()


# --- Flat names used by position_manager / order_executor / notifier -----------
# CAPITAL_USD historically pulled from BACKTEST.initial_capital ($100k) and was used
# as a sizing reference. For live small-account use this is wrong — prefer live equity
# at the call site. We retain the symbol for legacy compatibility (notifier footer,
# legacy executor) but allow override via env LIVE_CAPITAL_USD.
try:
    CAPITAL_USD = float(os.getenv("LIVE_CAPITAL_USD") or BACKTEST.initial_capital)
except (TypeError, ValueError):
    CAPITAL_USD = float(BACKTEST.initial_capital)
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
