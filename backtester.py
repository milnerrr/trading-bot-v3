"""Offline strategy validation — replay historical bars through the signal engine."""

import hashlib
import json
import logging
import os
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
from alpaca.data.historical import StockHistoricalDataClient
from alpaca.data.historical.news import NewsClient
from alpaca.data.requests import NewsRequest, StockBarsRequest
from alpaca.data.timeframe import TimeFrame

import config
from backtest_diagnostics import (
    REJECT_ATR_BELOW_THRESHOLD,
    REJECT_DAILY_CAP,
    REJECT_INSUFFICIENT_CONFLUENCE,
    REJECT_MISSING_INDICATOR_DATA,
    REJECT_NONE,
    REJECT_POSITION_OPEN,
    REJECT_RANKER_GATE,
    REJECT_SUPERSEDED,
    REJECT_TRADE_DIRECTION_DISABLED,
    REJECT_TREND_FILTER,
    BacktestSignalDiagnostics,
    format_signal_check_line,
    format_signal_check_minimal,
    extract_side_flags,
    _vol_ratio,
)
from candidate_ranking import (
    RankedCandidate,
    build_ranked_candidate,
    pick_best,
    recalculate_tie_break_for_capital,
)
from signal_engine import SignalEngine
from sentiment import (
    NewsArticle,
    SentimentAnalyzer,
    _news_articles_from_response,
    article_cache_key,
    flush_article_sentiment_cache,
    parse_article_published_at,
)
from stock_bars import get_stock_bars_sip_safe

logger = logging.getLogger(__name__)


def _datetime_utc_aware(dt: datetime) -> datetime:
    """Normalize to timezone-aware UTC (Alpaca client expects UTC-aware datetimes)."""
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _backtest_news_cache_enabled() -> bool:
    raw = (os.getenv("BACKTEST_NEWS_CACHE") or "").strip().lower()
    return raw in ("1", "true", "yes", "on")


def _news_corpus_cache_path(symbol: str, fetch_start: datetime, fetch_end: datetime) -> str:
    """Deterministic path for cached Alpaca news JSON (same symbol + fetch range → same file)."""
    payload = f"{symbol.upper()}|{fetch_start.isoformat()}|{fetch_end.isoformat()}"
    digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()[:32]
    base = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "backtest_news_corpus")
    os.makedirs(base, exist_ok=True)
    return os.path.join(base, f"{symbol.upper()}_{digest}.json")


def _serialize_news_corpus(corpus: List[NewsArticle]) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for a in corpus:
        pub = a.published_at.astimezone(timezone.utc).isoformat() if a.published_at else None
        rows.append({"headline": a.headline, "url": a.url, "published_at": pub})
    return rows


def _deserialize_news_corpus(rows: List[Dict[str, Any]]) -> List[NewsArticle]:
    out: List[NewsArticle] = []
    for row in rows:
        headline = str(row.get("headline") or "").strip()
        if not headline:
            continue
        url = str(row.get("url") or "").strip()
        pub_raw = row.get("published_at")
        pub: Optional[datetime] = None
        if pub_raw:
            try:
                s = str(pub_raw).strip().replace("Z", "+00:00")
                dt = datetime.fromisoformat(s)
                if dt.tzinfo is None:
                    dt = dt.replace(tzinfo=timezone.utc)
                pub = dt.astimezone(timezone.utc)
            except ValueError:
                pub = None
        out.append(NewsArticle(headline=headline, url=url, published_at=pub))
    return out


def _backtest_side_decision(
    side: str,
    long_c: int,
    short_c: int,
    required: int,
    allowed: set,
    trend_blocked: bool,
    final_dir: Optional[str],
    trade_opened: bool,
    open_side: Optional[str],
    atr: float,
    min_atr: float,
) -> Tuple[str, str]:
    """Per-side ENTER/REJECT for logging (mirrors backtester entry rules, not the engine)."""
    if side not in allowed:
        return "REJECT", REJECT_TRADE_DIRECTION_DISABLED
    if trend_blocked:
        return "REJECT", REJECT_TREND_FILTER
    pc = long_c if side == "long" else short_c
    oc = short_c if side == "long" else long_c
    if pc < required:
        return "REJECT", REJECT_INSUFFICIENT_CONFLUENCE
    if trade_opened and open_side == side:
        return "ENTER", REJECT_NONE
    if trade_opened and open_side != side:
        if oc >= required:
            return "REJECT", REJECT_SUPERSEDED
        return "REJECT", REJECT_INSUFFICIENT_CONFLUENCE
    if final_dir == side and atr < min_atr:
        return "REJECT", REJECT_ATR_BELOW_THRESHOLD
    if final_dir and final_dir != side and pc >= required:
        return "REJECT", REJECT_SUPERSEDED
    return "REJECT", REJECT_INSUFFICIENT_CONFLUENCE


class BacktestTrade:
    """Represents a single simulated trade."""

    def __init__(
        self,
        symbol: str,
        side: str,
        entry_price: float,
        entry_time: datetime,
        stop: float,
        target: float,
        qty: float,
    ) -> None:
        self.symbol = symbol
        self.side = side
        self.entry_price = entry_price
        self.entry_time = entry_time
        self.stop = stop
        self.target = target
        self.qty = qty
        self.exit_price: Optional[float] = None
        self.exit_time: Optional[datetime] = None
        self.pnl: float = 0.0
        self.exit_reason: str = ""

    def check_exit(self, high: float, low: float, close: float, bar_time: datetime) -> bool:
        """Check if stop or target is hit on the given bar. Returns True if exited."""
        if self.side == "long":
            if low <= self.stop:
                self.exit_price = self.stop
                self.exit_time = bar_time
                self.pnl = (self.stop - self.entry_price) * self.qty
                self.exit_reason = "stop"
                return True
            if high >= self.target:
                self.exit_price = self.target
                self.exit_time = bar_time
                self.pnl = (self.target - self.entry_price) * self.qty
                self.exit_reason = "target"
                return True
        else:  # short
            if high >= self.stop:
                self.exit_price = self.stop
                self.exit_time = bar_time
                self.pnl = (self.entry_price - self.stop) * self.qty
                self.exit_reason = "stop"
                return True
            if low <= self.target:
                self.exit_price = self.target
                self.exit_time = bar_time
                self.pnl = (self.entry_price - self.target) * self.qty
                self.exit_reason = "target"
                return True
        return False

    def force_close(self, close: float, bar_time: datetime) -> None:
        """Force close at EOD."""
        self.exit_price = close
        self.exit_time = bar_time
        if self.side == "long":
            self.pnl = (close - self.entry_price) * self.qty
        else:
            self.pnl = (self.entry_price - close) * self.qty
        self.exit_reason = "eod"


class Backtester:
    """Replays historical 5-min bars through the signal engine and simulates trades."""

    def __init__(self, capital: float = config.CAPITAL_USD) -> None:
        self.capital = capital
        self.data_client = StockHistoricalDataClient(
            api_key=config.ALPACA_DATA_KEY,
            secret_key=config.ALPACA_DATA_SECRET,
        )
        self.news_client = NewsClient(
            api_key=config.ALPACA_KEY,
            secret_key=config.ALPACA_SECRET,
        )
        self.sentiment = SentimentAnalyzer()
        self.signal_engine = SignalEngine()
        self.trades: List[BacktestTrade] = []

    def _strategy_config_summary(self, symbol: str) -> Dict[str, Any]:
        """Snapshot of confluence / TA-Lib settings used for this backtest symbol."""
        return {
            "signal_confluence": config.get_signal_confluence(symbol),
            "use_talib": bool(config.get_config_value(symbol, "use_talib")),
            "talib_confirmation_mode": str(
                config.get_config_value(symbol, "talib_confirmation_mode")
            ),
            "adx_period": int(config.get_config_value(symbol, "adx_period")),
            "adx_min": float(config.get_config_value(symbol, "adx_min")),
        }

    def download_bars(
        self, symbol: str, start: datetime, end: datetime
    ) -> Optional[pd.DataFrame]:
        """Download historical 5-min OHLCV bars from Alpaca."""
        try:
            request = StockBarsRequest(
                symbol_or_symbols=symbol,
                timeframe=TimeFrame.Minute,
                start=start,
                end=end,
                feed=config.ALPACA_BARS_FEED,
            )
            bars = get_stock_bars_sip_safe(self.data_client, request)
            df = bars.df
            if df.empty:
                logger.warning("No bars for %s between %s and %s", symbol, start, end)
                return None
            if isinstance(df.index, pd.MultiIndex):
                df = df.droplevel("symbol")
            df = df.reset_index()
            df.columns = [c.lower() for c in df.columns]
            return df
        except Exception as e:
            logger.error("Failed to download bars for %s: %s", symbol, e)
            return None

    def _normalize_bar_timestamps(self, df: pd.DataFrame) -> pd.DataFrame:
        """Ensure bars have a UTC timestamp column for deterministic replay."""
        out = df.copy()
        if "timestamp" in out.columns:
            out["timestamp"] = pd.to_datetime(out["timestamp"], utc=True)
            return out
        if isinstance(out.index, pd.DatetimeIndex):
            out = out.reset_index()
            if "timestamp" not in out.columns:
                out = out.rename(columns={out.columns[0]: "timestamp"})
            out["timestamp"] = pd.to_datetime(out["timestamp"], utc=True)
            return out
        # Last-resort fallback; this should not normally happen.
        out = out.reset_index().rename(columns={out.columns[0]: "timestamp"})
        out["timestamp"] = pd.to_datetime(out["timestamp"], utc=True, errors="coerce")
        return out

    @staticmethod
    def _bar_ts_utc(ts: Any) -> pd.Timestamp:
        """Normalize bar timestamp to tz-aware UTC (hashable portfolio alignment key)."""
        t = pd.Timestamp(ts)
        if t.tz is None:
            return t.tz_localize("UTC")
        return t.tz_convert("UTC")

    def _symbol_lookback_bars(self, symbol: str) -> int:
        adx_lookback = 0
        if bool(config.get_config_value(symbol, "use_talib")):
            if str(config.get_config_value(symbol, "talib_confirmation_mode")).strip().lower() == "adx":
                adx_lookback = int(config.get_config_value(symbol, "adx_period")) * 2 + 10
        return max(25, config.TREND_FILTER_EMA + 5, adx_lookback)

    def _prepare_symbol_bars(
        self,
        symbol: str,
        start: datetime,
        end: datetime,
        sentiment_score: float,
    ) -> Optional[Tuple[pd.DataFrame, pd.Series]]:
        """Download bars, compute indicators, normalize timestamps, attach per-bar sentiment."""
        df = self.download_bars(symbol, start, end)
        adx_extra = 0
        if bool(config.get_config_value(symbol, "use_talib")):
            if str(config.get_config_value(symbol, "talib_confirmation_mode")).strip().lower() == "adx":
                adx_extra = int(config.get_config_value(symbol, "adx_period")) * 2 + 10
        _min_len = max(30, config.TREND_FILTER_EMA + 10, adx_extra)
        if df is None or len(df) < _min_len:
            return None
        df = self.signal_engine.calculate_indicators(df)
        df = self._normalize_bar_timestamps(df)
        df = df.sort_values("timestamp").reset_index(drop=True)
        if not config.USE_SENTIMENT:
            sentiment_by_bar = pd.Series(
                [sentiment_score] * len(df), index=df.index, dtype=float
            )
            logger.info(
                "USE_SENTIMENT=false — skipping historical news; using fixed score %.2f for %s",
                sentiment_score,
                symbol,
            )
        else:
            try:
                corpus = self._fetch_historical_news_corpus(symbol, start, end)
                sentiment_by_bar = self._sentiment_series_for_bars(
                    symbol, df, corpus, sentiment_score
                )
                flush_article_sentiment_cache()
                logger.info(
                    "Historical news for %s: corpus=%d articles, %d bars (live-equivalent sentiment)",
                    symbol,
                    len(corpus),
                    len(df),
                )
            except Exception as e:
                logger.warning(
                    "Historical news sentiment failed for %s (%s). Falling back to fixed score %.2f.",
                    symbol,
                    e,
                    sentiment_score,
                )
                sentiment_by_bar = pd.Series(
                    [sentiment_score] * len(df), index=df.index, dtype=float
                )
        return df, sentiment_by_bar

    @staticmethod
    def _extract_next_page_token(news_obj: object) -> Optional[str]:
        token = getattr(news_obj, "next_page_token", None)
        if token:
            return str(token)
        data = getattr(news_obj, "data", None)
        if isinstance(data, dict):
            token = data.get("next_page_token")
            if token:
                return str(token)
        return None

    def _fetch_historical_news_corpus(
        self, symbol: str, start: datetime, end: datetime
    ) -> List[NewsArticle]:
        """Fetch news for [start - rolling_window, end] so early bars have a full relevance window.

        Uses the same article fields as live (headline, url, created_at → published_at).
        When ``BACKTEST_NEWS_CACHE`` is enabled, reads/writes JSON under ``data/backtest_news_corpus/``
        so repeat backtests skip re-downloading the same range from Alpaca.
        """
        start_u = _datetime_utc_aware(start)
        end_u = _datetime_utc_aware(end)
        fetch_start = start_u - timedelta(hours=float(config.SENTIMENT_ROLLING_WINDOW_HOURS))

        cache_path: Optional[str] = None
        if _backtest_news_cache_enabled():
            cache_path = _news_corpus_cache_path(symbol, fetch_start, end_u)
            if os.path.isfile(cache_path):
                try:
                    with open(cache_path, encoding="utf-8") as f:
                        rows = json.load(f)
                    if isinstance(rows, list):
                        loaded = _deserialize_news_corpus(rows)
                        logger.info(
                            "Loaded %d cached news articles for %s from %s",
                            len(loaded),
                            symbol,
                            os.path.basename(cache_path),
                        )
                        return loaded
                except (json.JSONDecodeError, OSError, TypeError, ValueError) as e:
                    logger.warning("Invalid news corpus cache %s (%s) — refetching", cache_path, e)

        corpus: List[NewsArticle] = []
        page_token: Optional[str] = None
        seen_tokens = set()

        while True:
            req_kwargs: Dict[str, Any] = {
                "symbols": symbol,
                "start": fetch_start,
                "end": end_u,
                "limit": 50,
            }
            if page_token:
                req_kwargs["page_token"] = page_token
            request = NewsRequest(**req_kwargs)
            news = self.news_client.get_news(request)
            fetched_articles = _news_articles_from_response(news)
            if not fetched_articles:
                break

            for article in fetched_articles:
                headline = str(getattr(article, "headline", "") or "").strip()
                if not headline:
                    continue
                url = str(getattr(article, "url", "") or "").strip()
                pub = parse_article_published_at(article)
                corpus.append(NewsArticle(headline=headline, url=url, published_at=pub))

            page_token = self._extract_next_page_token(news)
            if not page_token or page_token in seen_tokens:
                break
            seen_tokens.add(page_token)

        if _backtest_news_cache_enabled() and corpus:
            path = cache_path or _news_corpus_cache_path(symbol, fetch_start, end_u)
            try:
                with open(path, "w", encoding="utf-8") as f:
                    json.dump(_serialize_news_corpus(corpus), f, indent=0)
                logger.info(
                    "Wrote %d news articles for %s to cache %s",
                    len(corpus),
                    symbol,
                    os.path.basename(path),
                )
            except OSError as e:
                logger.warning("Could not write news corpus cache %s: %s", path, e)

        return corpus

    def _sentiment_series_for_bars(
        self,
        symbol: str,
        bars_df: pd.DataFrame,
        corpus: List[NewsArticle],
        fallback_score: float,
    ) -> pd.Series:
        """Per-bar sentiment matching live aggregation, optimized for replay length.

        - Sliding window over corpus sorted by ``published_at`` (avoids scanning all articles each bar).
        - Reuses the previous bar's score when the in-window article set is unchanged (no FinBERT/Claude redo).
        - Claude is omitted during backtests unless ``BACKTEST_SENTIMENT_USE_CLAUDE=true`` (huge latency otherwise).
        """
        neu = float(config.SENTIMENT_NEUTRAL_SCORE)
        use_claude_bt = config.BACKTEST_SENTIMENT_USE_CLAUDE
        if not use_claude_bt:
            logger.info(
                "Backtest sentiment: Claude disabled (default). Set BACKTEST_SENTIMENT_USE_CLAUDE=true for live parity."
            )

        sorted_corpus = [a for a in corpus if a.published_at is not None]
        sorted_corpus.sort(key=lambda a: a.published_at)  # type: ignore[misc]

        n = len(sorted_corpus)
        lo = 0
        hi = 0
        prev_fp: Optional[tuple[str, ...]] = None
        prev_score = neu
        window_td = timedelta(hours=float(config.SENTIMENT_ROLLING_WINDOW_HOURS))

        scores: List[float] = []
        for _, row in bars_df.iterrows():
            ts = row["timestamp"]
            try:
                bar_ts = pd.Timestamp(ts)
                if bar_ts.tz is None:
                    bar_ts = bar_ts.tz_localize("UTC")
                else:
                    bar_ts = bar_ts.tz_convert("UTC")
                now_dt = bar_ts.to_pydatetime()

                window_start = now_dt - window_td
                while lo < n and sorted_corpus[lo].published_at < window_start:
                    lo += 1
                while hi < n and sorted_corpus[hi].published_at <= now_dt:
                    hi += 1
                eligible = sorted_corpus[lo:hi]

                if not eligible:
                    scores.append(neu)
                    prev_fp = tuple()
                    prev_score = neu
                    continue

                fp = tuple(
                    sorted(
                        article_cache_key(a.url, a.headline, a.published_at) for a in eligible
                    )
                )
                if fp == prev_fp:
                    scores.append(prev_score)
                    continue

                prev_score = float(
                    self.sentiment.aggregate_sentiment_for_eligible(
                        symbol, eligible, use_claude=use_claude_bt
                    )
                )
                prev_fp = fp
                scores.append(prev_score)
            except Exception as e:
                logger.debug("Sentiment at bar failed for %s: %s — fallback %.2f", symbol, e, fallback_score)
                scores.append(float(fallback_score))
        return pd.Series(scores, index=bars_df.index, dtype=float)

    @staticmethod
    def _strategy_config_for_symbol(symbol: str) -> Dict[str, Any]:
        """Return the effective strategy config values used for a symbol."""
        cfg = config.get_ticker_config(symbol)
        return {
            "stop_atr_mult": float(cfg["stop_atr_mult"]),
            "target_atr_mult": float(cfg["target_atr_mult"]),
            "rsi_long_min": float(cfg["rsi_long_min"]),
            "rsi_short_max": float(cfg["rsi_short_max"]),
            "sentiment_threshold": float(cfg["sentiment_threshold"]),
            "min_atr": float(cfg["min_atr"]),
            "volume_multiplier": float(cfg["volume_multiplier"]),
            "position_size_pct": float(cfg["position_size_pct"]),
            "signal_confluence": int(cfg["signal_confluence"]),
            "trade_directions": list(cfg["trade_directions"]),
        }

    def run(
        self,
        symbol: str,
        start: datetime,
        end: datetime,
        sentiment_score: Optional[float] = None,
        shared_daily_trades: Optional[Dict[str, int]] = None,
    ) -> Dict[str, Any]:
        """Run backtest for a single symbol over a date range.

        Entries use the same gates as live: ``build_ranked_candidate`` conviction tiers,
        ``CONVICTION_SCORE_MIN``, fractional sizing vs ``self.capital``, and bracket math from config.

        Args:
            symbol: Ticker to backtest.
            start: Start datetime.
            end: End datetime.
            sentiment_score: Fallback / fixed score for bars without aligned news.
                Defaults to ``config.SENTIMENT_NEUTRAL_SCORE`` (matches live no-news).
            shared_daily_trades: Optional shared date->entry-count mapping.
                Pass the same dict across multiple symbol runs to enforce
                MAX_TRADES_PER_DAY globally (portfolio-level) in backtests.

        Returns:
            Summary dict with stats and trade log.
        """
        if sentiment_score is None:
            sentiment_score = float(config.SENTIMENT_NEUTRAL_SCORE)
        else:
            sentiment_score = float(sentiment_score)

        logger.info("Backtesting %s from %s to %s", symbol, start, end)

        prepared = self._prepare_symbol_bars(symbol, start, end, sentiment_score)
        if prepared is None:
            return {
                "error": "Insufficient data",
                "strategy": self._strategy_config_summary(symbol),
                "signal_diagnostics": None,
            }
        df, sentiment_by_bar = prepared

        trades: List[BacktestTrade] = []
        open_trade: Optional[BacktestTrade] = None
        daily_trades: Dict[str, int] = shared_daily_trades if shared_daily_trades is not None else {}  # date -> count

        diag = BacktestSignalDiagnostics(
            config.BACKTEST_VERBOSE_SIGNALS,
            config.BACKTEST_VERBOSE_MAX_ROWS_PER_TICKER,
        )

        lookback = self._symbol_lookback_bars(symbol)

        min_atr_sym = float(config.get_min_atr(symbol))
        vol_mult_cfg = float(config.get_config_value(symbol, "volume_multiplier"))

        for i in range(lookback, len(df)):
            bar = df.iloc[i]
            bar_time = pd.Timestamp(bar["timestamp"]) if "timestamp" in bar else pd.Timestamp.now()
            bar_date = str(bar_time.date()) if hasattr(bar_time, "date") else ""
            high = bar["high"]
            low = bar["low"]
            close = float(bar["close"])

            # Check exit for open trade
            if open_trade is not None:
                if open_trade.check_exit(high, low, close, bar_time):
                    trades.append(open_trade)
                    open_trade = None
                if diag.enabled and diag._can_log(symbol):
                    diag.log_line(
                        symbol,
                        format_signal_check_minimal(bar_time, symbol, REJECT_POSITION_OPEN),
                    )
                    diag.record_bar_outcome(symbol, REJECT_POSITION_OPEN)
                continue

            # Max trades per day (count entries opened on this date)
            today_count = daily_trades.get(bar_date, 0)
            if today_count >= config.MAX_TRADES_PER_DAY:
                if diag.enabled and diag._can_log(symbol):
                    diag.log_line(
                        symbol,
                        format_signal_check_minimal(bar_time, symbol, REJECT_DAILY_CAP),
                    )
                    diag.record_bar_outcome(symbol, REJECT_DAILY_CAP)
                continue

            # Evaluate signal using preceding bars
            window = df.iloc[max(0, i - 99):i + 1].copy()
            signal = self.signal_engine.evaluate_signals(
                window,
                float(sentiment_by_bar.iloc[i]),
                symbol=symbol,
            )

            diag.record_eval_stats(symbol, signal)

            allowed = set(config.get_allowed_trade_directions(symbol))

            if signal is None:
                if diag.enabled and diag._can_log(symbol):
                    diag.log_line(
                        symbol,
                        format_signal_check_minimal(bar_time, symbol, REJECT_MISSING_INDICATOR_DATA),
                    )
                    diag.record_bar_outcome(symbol, REJECT_MISSING_INDICATOR_DATA)
                continue

            trend_blocked = bool(signal.get("trend_filter_blocked"))
            final_dir = signal.get("direction")
            atr = float(signal["atr"])
            rsi_val = float(signal["rsi"])
            sentiment_v = float(signal["sentiment"])
            adx_v = signal.get("adx")
            vol_avg = signal["vol_avg20"]
            volume = float(signal["volume"])
            vr = _vol_ratio(volume, vol_avg)
            long_c = int(sum(signal["long_signals"].values()))
            short_c = int(sum(signal["short_signals"].values()))
            req = int(signal["confluence_required"])
            atr_ok = atr >= min_atr_sym
            trade_opened = bool(final_dir) and atr_ok

            open_side: Optional[str] = final_dir if trade_opened else None

            for side in ("long", "short"):
                sig_map = signal[f"{side}_signals"]
                rsi_b, vol_b, sent_b, directional_b, talib_b = extract_side_flags(sig_map)
                pc = long_c if side == "long" else short_c
                dec, rreason = _backtest_side_decision(
                    side,
                    long_c,
                    short_c,
                    req,
                    allowed,
                    trend_blocked,
                    final_dir,
                    trade_opened,
                    open_side,
                    atr,
                    min_atr_sym,
                )
                diag.by_ticker[symbol].record_row_components(
                    side,
                    rsi_b,
                    vol_b,
                    sent_b,
                    directional_b,
                    atr_ok,
                    talib_b,
                )
                if diag.enabled and diag._can_log(symbol):
                    line = format_signal_check_line(
                        ts=bar_time,
                        ticker=symbol,
                        direction=side,
                        close=close,
                        atr=atr,
                        rsi_val=rsi_val,
                        sentiment=sentiment_v,
                        vol_ratio=vr,
                        adx=adx_v if adx_v is not None and pd.notna(adx_v) else None,
                        signal_rsi=rsi_b,
                        signal_volume=vol_b,
                        signal_sentiment=sent_b,
                        signal_atr=atr_ok,
                        signal_directional=directional_b,
                        signal_talib_adx=talib_b,
                        passed=pc,
                        required=req,
                        decision=dec,
                        reject_reason=rreason if dec == "REJECT" else REJECT_NONE,
                        volume_multiplier=vol_mult_cfg,
                    )
                    diag.log_line(symbol, line)

            if not trade_opened:
                if trend_blocked:
                    primary = REJECT_TREND_FILTER
                elif final_dir is None:
                    primary = REJECT_INSUFFICIENT_CONFLUENCE
                elif final_dir is not None and atr < min_atr_sym:
                    primary = REJECT_ATR_BELOW_THRESHOLD
                else:
                    primary = REJECT_INSUFFICIENT_CONFLUENCE
                diag.record_bar_outcome(symbol, primary)

            if signal is None or signal["direction"] is None:
                continue

            cand_bt = build_ranked_candidate(symbol, sentiment_v, signal)
            if cand_bt is None:
                if diag.enabled and diag._can_log(symbol):
                    diag.log_line(
                        symbol,
                        format_signal_check_minimal(bar_time, symbol, REJECT_RANKER_GATE),
                    )
                diag.record_bar_outcome(symbol, REJECT_RANKER_GATE)
                continue
            if float(cand_bt.composite_score) < float(config.CONVICTION_SCORE_MIN):
                if diag.enabled and diag._can_log(symbol):
                    diag.log_line(
                        symbol,
                        format_signal_check_minimal(bar_time, symbol, REJECT_RANKER_GATE),
                    )
                diag.record_bar_outcome(symbol, REJECT_RANKER_GATE)
                continue

            direction_bt = cand_bt.signal["direction"]
            if direction_bt is None:
                continue
            price = close
            atr_bt = float(cand_bt.signal["atr"])
            qty = max(round(self.capital * cand_bt.position_size_pct / price, 2), 0.0)
            if qty <= 0:
                continue

            stop_mult = config.get_stop_atr_mult(symbol)
            target_mult = config.get_target_atr_mult(symbol)
            if direction_bt == "long":
                stop = round(price - atr_bt * stop_mult, 2)
                target = round(price + atr_bt * target_mult, 2)
            else:
                stop = round(price + atr_bt * stop_mult, 2)
                target = round(price - atr_bt * target_mult, 2)

            diag.record_entry_accept(symbol, int(cand_bt.signal.get("confidence", 0)), req)

            open_trade = BacktestTrade(
                symbol=symbol,
                side=direction_bt,
                entry_price=price,
                entry_time=bar_time,
                stop=stop,
                target=target,
                qty=qty,
            )
            daily_trades[bar_date] = today_count + 1

        # Force close any remaining open trade
        if open_trade is not None:
            last_bar = df.iloc[-1]
            last_time = pd.Timestamp(last_bar.get("timestamp", pd.Timestamp.now()))
            open_trade.force_close(last_bar["close"], last_time)
            trades.append(open_trade)

        self.trades = trades
        return self._compute_summary(
            trades,
            symbol,
            start,
            end,
            signal_diagnostics=diag.to_dict(),
            strategy_config=self._strategy_config_for_symbol(symbol),
        )

    def run_portfolio_ranked(
        self,
        watchlist: List[str],
        start: datetime,
        end: datetime,
        sentiment_score: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Time-aligned portfolio replay: rank flat names each bar like live ``main`` (+ conviction sizing).

        At each shared timestamp opens **at most one** new position among symbols we are flat on,
        using ``pick_best`` on candidates that pass ``build_ranked_candidate`` and
        ``CONVICTION_SCORE_MIN``. Honors ``MAX_TRADES_PER_DAY`` across all symbols.
        Rotation / 1‑minute logic is **not** simulated (5‑minute bar cadence).
        """
        if sentiment_score is None:
            sentiment_score = float(config.SENTIMENT_NEUTRAL_SCORE)
        else:
            sentiment_score = float(sentiment_score)

        wl = [s.upper() for s in watchlist]
        logger.info(
            "Portfolio ranked backtest: %s from %s to %s",
            wl,
            start,
            end,
        )

        prepared: Dict[str, Tuple[pd.DataFrame, pd.Series]] = {}
        lookbacks: Dict[str, int] = {}
        for sym in wl:
            p = self._prepare_symbol_bars(sym, start, end, sentiment_score)
            if p is None:
                return {
                    "error": f"Insufficient data for {sym}",
                    "strategy": self._strategy_config_summary(sym),
                    "signal_diagnostics": None,
                    "symbol": f"PORTFOLIO[{','.join(wl)}]",
                }
            prepared[sym] = p
            lookbacks[sym] = self._symbol_lookback_bars(sym)

        idx_by_ts: Dict[str, Dict[pd.Timestamp, int]] = {}
        all_ts_keys: List[pd.Timestamp] = []
        ts_seen: set = set()
        for sym, (df, _) in prepared.items():
            idx_by_ts[sym] = {}
            for i in range(len(df)):
                tk = self._bar_ts_utc(df.iloc[i]["timestamp"])
                idx_by_ts[sym][tk] = i
                if tk not in ts_seen:
                    ts_seen.add(tk)
                    all_ts_keys.append(tk)
        all_ts_keys.sort(key=lambda x: x.value)

        diag = BacktestSignalDiagnostics(
            config.BACKTEST_VERBOSE_SIGNALS,
            config.BACKTEST_VERBOSE_MAX_ROWS_PER_TICKER,
        )

        trades: List[BacktestTrade] = []
        open_positions: Dict[str, BacktestTrade] = {}
        daily_trades: Dict[str, int] = {}

        for ts_bar in all_ts_keys:
            bar_bundle: Dict[str, Tuple[int, Any]] = {}
            for sym in wl:
                m = idx_by_ts[sym]
                if ts_bar not in m:
                    continue
                i_loc = m[ts_bar]
                bar_bundle[sym] = (i_loc, prepared[sym][0].iloc[i_loc])

            bar_time = ts_bar

            # Exits first (any symbol with a bar at this time)
            for sym in list(open_positions.keys()):
                if sym not in bar_bundle:
                    continue
                _i, row = bar_bundle[sym]
                hi = float(row["high"])
                lo = float(row["low"])
                cl = float(row["close"])
                pos = open_positions[sym]
                if pos.check_exit(hi, lo, cl, bar_time):
                    trades.append(pos)
                    del open_positions[sym]

            bar_date = str(bar_time.date())
            if daily_trades.get(bar_date, 0) >= config.MAX_TRADES_PER_DAY:
                continue

            held = set(open_positions.keys())
            candidates_pf: List[RankedCandidate] = []
            for sym in wl:
                if sym in held:
                    continue
                if sym not in bar_bundle:
                    continue
                i_loc, _row = bar_bundle[sym]
                if i_loc < lookbacks[sym]:
                    continue
                df_sym, sent_ser = prepared[sym]
                window = df_sym.iloc[max(0, i_loc - 99): i_loc + 1].copy()
                sentiment_v_bar = float(sent_ser.iloc[i_loc])
                sig_p = self.signal_engine.evaluate_signals(
                    window,
                    sentiment_v_bar,
                    symbol=sym,
                )
                diag.record_eval_stats(sym, sig_p)

                cand_p = None
                if sig_p is not None:
                    cand_p = build_ranked_candidate(sym, sentiment_v_bar, sig_p)
                    if cand_p is not None:
                        cand_p = recalculate_tie_break_for_capital(cand_p, self.capital)
                        candidates_pf.append(cand_p)

            qualified_pf = [
                c for c in candidates_pf
                if float(c.composite_score) >= float(config.CONVICTION_SCORE_MIN)
            ]
            best_pf = pick_best(qualified_pf)
            if best_pf is None:
                continue

            direction_pf = best_pf.signal["direction"]
            if direction_pf is None:
                continue
            price_pf = float(best_pf.signal["close"])
            atr_pf = float(best_pf.signal["atr"])
            qty_pf = max(round(self.capital * best_pf.position_size_pct / price_pf, 2), 0.0)
            if qty_pf <= 0:
                continue

            stop_mult_pf = config.get_stop_atr_mult(best_pf.symbol)
            target_mult_pf = config.get_target_atr_mult(best_pf.symbol)
            if direction_pf == "long":
                stop_pf = round(price_pf - atr_pf * stop_mult_pf, 2)
                target_pf = round(price_pf + atr_pf * target_mult_pf, 2)
            else:
                stop_pf = round(price_pf + atr_pf * stop_mult_pf, 2)
                target_pf = round(price_pf - atr_pf * target_mult_pf, 2)

            req_pf = int(best_pf.signal.get("confluence_required", config.get_signal_confluence(best_pf.symbol)))
            diag.record_entry_accept(
                best_pf.symbol,
                int(best_pf.signal.get("confidence", 0)),
                req_pf,
            )

            open_positions[best_pf.symbol] = BacktestTrade(
                symbol=best_pf.symbol,
                side=direction_pf,
                entry_price=price_pf,
                entry_time=bar_time,
                stop=stop_pf,
                target=target_pf,
                qty=qty_pf,
            )
            daily_trades[bar_date] = daily_trades.get(bar_date, 0) + 1

        for sym in list(open_positions.keys()):
            df_sym, _ = prepared[sym]
            last_bar_pf = df_sym.iloc[-1]
            last_ts = pd.Timestamp(last_bar_pf.get("timestamp", pd.Timestamp.now()))
            if last_ts.tz is None:
                last_ts = last_ts.tz_localize("UTC")
            else:
                last_ts = last_ts.tz_convert("UTC")
            pos_fc = open_positions[sym]
            pos_fc.force_close(float(last_bar_pf["close"]), last_ts)
            trades.append(pos_fc)
            del open_positions[sym]

        self.trades = trades
        portfolio_strategy_config: Dict[str, Any] = {
            "mode": "portfolio_ranked",
            "watchlist": wl,
            "capital": float(self.capital),
            "conviction_score_min": float(config.CONVICTION_SCORE_MIN),
            "per_symbol": {s: self._strategy_config_for_symbol(s) for s in wl},
        }

        summary_pf = self._compute_summary(
            trades,
            wl[0],
            start,
            end,
            signal_diagnostics=diag.to_dict(),
            strategy_config=portfolio_strategy_config,
        )
        summary_pf["symbol"] = "PORTFOLIO [" + ",".join(wl) + "]"
        strat_pf = summary_pf.get("strategy") or {}
        summary_pf["strategy"] = {
            **strat_pf,
            "portfolio_ranked": True,
            "conviction_floor": float(config.CONVICTION_SCORE_MIN),
        }
        return summary_pf

    def _compute_summary(
        self,
        trades: List[BacktestTrade],
        symbol: str,
        start: datetime,
        end: datetime,
        *,
        signal_diagnostics: Optional[Dict[str, Any]] = None,
        strategy_config: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Compute summary statistics from a list of backtest trades."""
        strategy_config = strategy_config or self._strategy_config_for_symbol(symbol)
        if not trades:
            out: Dict[str, Any] = {
                "symbol": symbol,
                "start": str(start),
                "end": str(end),
                "strategy_config": strategy_config,
                "total_trades": 0,
                "wins": 0,
                "losses": 0,
                "win_rate": 0.0,
                "total_pnl": 0.0,
                "max_drawdown": 0.0,
                "trade_log": [],
                "strategy": self._strategy_config_summary(symbol),
            }
            if signal_diagnostics is not None:
                out["signal_diagnostics"] = signal_diagnostics
            return out

        pnls = [t.pnl for t in trades]
        wins = [p for p in pnls if p > 0]
        losses = [p for p in pnls if p <= 0]
        total_pnl = sum(pnls)

        # Max drawdown from cumulative P&L
        cumulative = []
        running = 0.0
        for p in pnls:
            running += p
            cumulative.append(running)

        peak = cumulative[0]
        max_drawdown = 0.0
        for val in cumulative:
            if val > peak:
                peak = val
            dd = peak - val
            if dd > max_drawdown:
                max_drawdown = dd

        trade_log = []
        for t in trades:
            trade_log.append({
                "symbol": t.symbol,
                "side": t.side,
                "entry_price": t.entry_price,
                "entry_time": str(t.entry_time),
                "exit_price": t.exit_price,
                "exit_time": str(t.exit_time),
                "pnl": round(t.pnl, 2),
                "exit_reason": t.exit_reason,
            })

        summary = {
            "symbol": symbol,
            "start": str(start),
            "end": str(end),
            "strategy_config": strategy_config,
            "total_trades": len(trades),
            "wins": len(wins),
            "losses": len(losses),
            "win_rate": len(wins) / len(trades) if trades else 0.0,
            "total_pnl": round(total_pnl, 2),
            "avg_pnl": round(total_pnl / len(trades), 2),
            "max_drawdown": round(max_drawdown, 2),
            "trade_log": trade_log,
            "strategy": self._strategy_config_summary(symbol),
        }
        if signal_diagnostics is not None:
            summary["signal_diagnostics"] = signal_diagnostics

        logger.info("Backtest complete: %d trades, %.1f%% win rate, P&L=$%.2f, MaxDD=$%.2f",
                     summary["total_trades"], summary["win_rate"] * 100,
                     summary["total_pnl"], summary["max_drawdown"])
        return summary

    def print_summary(self, summary: Dict[str, Any]) -> None:
        """Pretty-print backtest results to console."""
        print(f"\n{'='*60}")
        print(f"Backtest: {summary.get('symbol', '?')} | {summary.get('start', '')} → {summary.get('end', '')}")
        print(f"{'='*60}")
        strat = summary.get("strategy") or {}
        if strat:
            print("Strategy config:")
            print(f"  signal_confluence:    {strat.get('signal_confluence')}")
            print(f"  use_talib:            {strat.get('use_talib')}")
            print(f"  talib mode:           {strat.get('talib_confirmation_mode')}")
            print(f"  adx_period / adx_min: {strat.get('adx_period')} / {strat.get('adx_min')}")
            print(f"{'-'*60}")
        print(f"Total Trades:  {summary.get('total_trades', 0)}")
        print(f"Wins:          {summary.get('wins', 0)}")
        print(f"Losses:        {summary.get('losses', 0)}")
        print(f"Win Rate:      {summary.get('win_rate', 0):.1%}")
        print(f"Total P&L:     ${summary.get('total_pnl', 0):.2f}")
        print(f"Avg P&L/Trade: ${summary.get('avg_pnl', 0):.2f}")
        print(f"Max Drawdown:  ${summary.get('max_drawdown', 0):.2f}")
        cfg = summary.get("strategy_config")
        if cfg:
            print("Strategy Config:")
            if cfg.get("mode") == "portfolio_ranked":
                print("  mode:                portfolio_ranked (live-aligned rank + conviction sizing)")
                print(f"  watchlist:           {cfg.get('watchlist')}")
                print(f"  backtest_capital:    {cfg.get('capital')}")
                print(f"  conviction_floor:    {cfg.get('conviction_score_min')}")
                per = cfg.get("per_symbol") or {}
                for tick, sub in per.items():
                    print(f"    [{tick}] confluence≥{sub.get('signal_confluence')} | pos_cap%={sub.get('position_size_pct')}")
            else:
                print(f"  stop_atr_mult:       {cfg.get('stop_atr_mult')}")
                print(f"  target_atr_mult:     {cfg.get('target_atr_mult')}")
                print(f"  rsi_long_min:        {cfg.get('rsi_long_min')}")
                print(f"  rsi_short_max:       {cfg.get('rsi_short_max')}")
                print(f"  sentiment_threshold: {cfg.get('sentiment_threshold')}")
                print(f"  min_atr:             {cfg.get('min_atr')}")
                print(f"  volume_multiplier:   {cfg.get('volume_multiplier')}")
                print(f"  position_size_pct:   {cfg.get('position_size_pct')}")
                print(f"  signal_confluence:   {cfg.get('signal_confluence')}")
                print(f"  trade_directions:    {cfg.get('trade_directions')}")
        print(f"{'='*60}")

        if summary.get("trade_log"):
            print(f"\n{'Trade Log':^60}")
            print(f"{'-'*60}")
            for t in summary["trade_log"]:
                pnl_str = f"+${t['pnl']:.2f}" if t["pnl"] >= 0 else f"-${abs(t['pnl']):.2f}"
                print(f"  {t['side']:5s} {t['symbol']} @ ${t['entry_price']:.2f} → "
                      f"${t['exit_price']:.2f} | {pnl_str:>10s} | {t['exit_reason']}")

        sd = summary.get("signal_diagnostics")
        if sd and sd.get("tickers"):
            print(f"\n{'Signal diagnostics summary':^60}")
            print(f"{'-'*60}")
            print(json.dumps(sd, indent=2, default=str))
            print(f"{'-'*60}")
        print()


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Backtest trading strategy")
    parser.add_argument("--symbol", default="TSLA", help="Symbol to backtest")
    parser.add_argument(
        "--watchlist",
        action="store_true",
        help="Time-aligned portfolio backtest on config.WATCHLIST (matches live ranker + conviction sizing + shared daily entry cap)",
    )
    parser.add_argument("--days", type=int, default=30, help="Number of days to look back")
    parser.add_argument(
        "--sentiment",
        type=float,
        default=float(config.SENTIMENT_NEUTRAL_SCORE),
        help=f"Fallback sentiment when bar has no aligned news (default: {config.SENTIMENT_NEUTRAL_SCORE}, matches live no-news)",
    )
    args = parser.parse_args()

    end = datetime.utcnow()
    start = end - timedelta(days=args.days)

    bt = Backtester()
    if args.watchlist:
        symbols = list(config.WATCHLIST)
        results_pf = bt.run_portfolio_ranked(
            symbols,
            start,
            end,
            sentiment_score=args.sentiment,
        )
        bt.print_summary(results_pf)
    else:
        results = bt.run(args.symbol, start, end, sentiment_score=args.sentiment)
        bt.print_summary(results)
