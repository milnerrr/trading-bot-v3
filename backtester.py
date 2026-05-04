"""Offline strategy validation — replay historical bars through the signal engine."""

import logging
import os
import shelve
from hashlib import sha1
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
from alpaca.data.historical import StockHistoricalDataClient
from alpaca.data.historical.news import NewsClient
from alpaca.data.requests import NewsRequest, StockBarsRequest
from alpaca.data.timeframe import TimeFrame

import config
from signal_engine import SignalEngine
from sentiment import SentimentAnalyzer, _news_articles_from_response
from stock_bars import get_stock_bars_sip_safe

logger = logging.getLogger(__name__)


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
        qty: int,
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
        self.sentiment_cache_path = os.path.join(
            os.path.dirname(__file__),
            "backtest_logs",
            "sentiment_cache",
        )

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

    def _download_historical_news_sentiment(
        self, symbol: str, start: datetime, end: datetime
    ) -> pd.DataFrame:
        """Fetch all historical news in [start, end] and score with FinBERT + Claude fallback."""
        scored_inputs: List[Tuple[pd.Timestamp, str]] = []
        page_token: Optional[str] = None
        seen_tokens = set()
        os.makedirs(os.path.dirname(self.sentiment_cache_path), exist_ok=True)

        with shelve.open(self.sentiment_cache_path) as cache:
            while True:
                req_kwargs: Dict[str, Any] = {
                    "symbols": symbol,
                    "start": start,
                    "end": end,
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
                    created_at = getattr(article, "created_at", None)
                    if not headline or created_at is None:
                        continue
                    ts = pd.to_datetime(created_at, utc=True, errors="coerce")
                    if pd.isna(ts):
                        continue
                    scored_inputs.append((ts, headline))

                page_token = self._extract_next_page_token(news)
                if not page_token or page_token in seen_tokens:
                    break
                seen_tokens.add(page_token)

        if not scored_inputs:
            return pd.DataFrame(columns=["timestamp", "sentiment_score"])

        # Match live sentiment behavior more closely: score batches of headlines, then
        # apply Claude fallback only for ambiguous FinBERT results.
        rows: List[Dict[str, Any]] = []
        article_df = pd.DataFrame(scored_inputs, columns=["timestamp", "headline"])
        article_df["news_minute"] = article_df["timestamp"].dt.floor("min")

        with shelve.open(self.sentiment_cache_path) as cache:
            for news_minute, grp in article_df.groupby("news_minute", sort=True):
                headlines = [str(h).strip() for h in grp["headline"].tolist() if str(h).strip()]
                if not headlines:
                    continue
                digest_input = "||".join(sorted(headlines))
                batch_hash = sha1(digest_input.encode("utf-8")).hexdigest()
                cache_key = f"{symbol}|{news_minute.isoformat()}|batch|{batch_hash}"
                if cache_key in cache:
                    score = float(cache[cache_key])
                else:
                    score = float(self.sentiment._score_finbert(headlines))
                    if 0.4 <= score <= 0.6:
                        score = float(self.sentiment._score_claude(headlines, symbol))
                    cache[cache_key] = score
                rows.append({"timestamp": news_minute, "sentiment_score": score})

        if not rows:
            return pd.DataFrame(columns=["timestamp", "sentiment_score"])

        news_df = pd.DataFrame(rows)
        news_df = news_df.sort_values("timestamp")
        return news_df

    def _align_news_sentiment_to_bars(
        self,
        bars_df: pd.DataFrame,
        news_df: pd.DataFrame,
        fallback_score: float,
    ) -> pd.Series:
        """Align news sentiment to bars using backward as-of merge (no lookahead bias)."""
        if news_df.empty:
            return pd.Series([fallback_score] * len(bars_df), index=bars_df.index, dtype=float)

        bars_ts = bars_df[["timestamp"]].copy().sort_values("timestamp")
        aligned = pd.merge_asof(
            bars_ts,
            news_df[["timestamp", "sentiment_score"]].sort_values("timestamp"),
            on="timestamp",
            direction="backward",
            allow_exact_matches=True,
        )
        return aligned["sentiment_score"].fillna(fallback_score).astype(float)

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
        sentiment_score: float = 0.6,
        shared_daily_trades: Optional[Dict[str, int]] = None,
    ) -> Dict[str, Any]:
        """Run backtest for a single symbol over a date range.

        Args:
            symbol: Ticker to backtest.
            start: Start datetime.
            end: End datetime.
            sentiment_score: Fixed sentiment score (no live news in backtest).
            shared_daily_trades: Optional shared date->entry-count mapping.
                Pass the same dict across multiple symbol runs to enforce
                MAX_TRADES_PER_DAY globally (portfolio-level) in backtests.

        Returns:
            Summary dict with stats and trade log.
        """
        logger.info("Backtesting %s from %s to %s", symbol, start, end)

        df = self.download_bars(symbol, start, end)
        _min_len = max(30, config.TREND_FILTER_EMA + 10)
        if df is None or len(df) < _min_len:
            return {"error": "Insufficient data"}

        df = self.signal_engine.calculate_indicators(df)
        df = self._normalize_bar_timestamps(df)
        df = df.sort_values("timestamp").reset_index(drop=True)

        try:
            news_df = self._download_historical_news_sentiment(symbol, start, end)
            sentiment_by_bar = self._align_news_sentiment_to_bars(df, news_df, sentiment_score)
            logger.info(
                "Historical news loaded for %s: %d articles across %d bars",
                symbol,
                len(news_df),
                len(df),
            )
        except Exception as e:
            logger.warning(
                "Historical news sentiment failed for %s (%s). Falling back to fixed score %.2f.",
                symbol,
                e,
                sentiment_score,
            )
            sentiment_by_bar = pd.Series([sentiment_score] * len(df), index=df.index, dtype=float)

        trades: List[BacktestTrade] = []
        open_trade: Optional[BacktestTrade] = None
        day_trade_dates: List[str] = []  # PDT tracking
        daily_trades: Dict[str, int] = shared_daily_trades if shared_daily_trades is not None else {}  # date -> count

        # Enough history for EMA(50) and the signal engine (see config.TREND_FILTER_EMA)
        lookback = max(25, config.TREND_FILTER_EMA + 5)

        for i in range(lookback, len(df)):
            bar = df.iloc[i]
            bar_time = pd.Timestamp(bar["timestamp"]) if "timestamp" in bar else pd.Timestamp.now()
            bar_date = str(bar_time.date()) if hasattr(bar_time, "date") else ""
            high = bar["high"]
            low = bar["low"]
            close = bar["close"]

            # Check exit for open trade
            if open_trade is not None:
                if open_trade.check_exit(high, low, close, bar_time):
                    trades.append(open_trade)
                    # Track day trade for PDT
                    entry_date = str(open_trade.entry_time.date()) if hasattr(open_trade.entry_time, "date") else ""
                    if entry_date == bar_date:
                        day_trade_dates.append(bar_date)
                    open_trade = None
                continue

            # PDT check: count day trades in last 5 unique dates
            recent_dates = set(day_trade_dates[-15:])  # last 15 entries covers 5 biz days
            # Count unique dates with day trades in last 5 trading days
            rolling_count = len([d for d in recent_dates if d >= str((bar_time - timedelta(days=7)).date())])
            if rolling_count >= config.MAX_DAY_TRADES_ROLLING_5_DAYS:
                continue

            # Max trades per day (count entries opened on this date)
            today_count = daily_trades.get(bar_date, 0)
            if today_count >= config.MAX_TRADES_PER_DAY:
                continue

            # Evaluate signal using preceding bars
            window = df.iloc[max(0, i - 99):i + 1].copy()
            signal = self.signal_engine.evaluate_signals(
                window,
                float(sentiment_by_bar.iloc[i]),
                symbol=symbol,
            )

            if signal is None or signal["direction"] is None:
                continue

            atr = signal["atr"]
            if atr < config.get_min_atr(symbol):
                continue

            direction = signal["direction"]
            price = close
            confluence = int(signal.get("confidence", 0))
            frac = config.get_position_size_pct(symbol)
            qty = max(int((self.capital * frac) / price), 1)

            stop_mult = config.get_stop_atr_mult(symbol)
            target_mult = config.get_target_atr_mult(symbol)
            if direction == "long":
                stop = round(price - atr * stop_mult, 2)
                target = round(price + atr * target_mult, 2)
            else:
                stop = round(price + atr * stop_mult, 2)
                target = round(price - atr * target_mult, 2)

            open_trade = BacktestTrade(
                symbol=symbol,
                side=direction,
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
            strategy_config=self._strategy_config_for_symbol(symbol),
        )

    def _compute_summary(
        self,
        trades: List[BacktestTrade],
        symbol: str,
        start: datetime,
        end: datetime,
        strategy_config: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Compute summary statistics from a list of backtest trades."""
        strategy_config = strategy_config or self._strategy_config_for_symbol(symbol)
        if not trades:
            return {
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
            }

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
        }

        logger.info("Backtest complete: %d trades, %.1f%% win rate, P&L=$%.2f, MaxDD=$%.2f",
                     summary["total_trades"], summary["win_rate"] * 100,
                     summary["total_pnl"], summary["max_drawdown"])
        return summary

    def print_summary(self, summary: Dict[str, Any]) -> None:
        """Pretty-print backtest results to console."""
        print(f"\n{'='*60}")
        print(f"Backtest: {summary.get('symbol', '?')} | {summary.get('start', '')} → {summary.get('end', '')}")
        print(f"{'='*60}")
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
        print()


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Backtest trading strategy")
    parser.add_argument("--symbol", default="TSLA", help="Symbol to backtest")
    parser.add_argument(
        "--watchlist",
        action="store_true",
        help="Backtest all symbols in config.WATCHLIST in one process",
    )
    parser.add_argument(
        "--portfolio-limit",
        action="store_true",
        help="When used with --watchlist, enforce a shared daily max-trades limit across all symbols",
    )
    parser.add_argument("--days", type=int, default=30, help="Number of days to look back")
    parser.add_argument("--sentiment", type=float, default=0.6, help="Fixed sentiment score")
    args = parser.parse_args()

    end = datetime.utcnow()
    start = end - timedelta(days=args.days)

    bt = Backtester()
    if args.watchlist:
        symbols = list(config.WATCHLIST)
        shared_daily_trades: Optional[Dict[str, int]] = {} if args.portfolio_limit else None
        all_results: List[Dict[str, Any]] = []
        total_trades = 0
        total_pnl = 0.0
        total_wins = 0
        total_losses = 0

        for symbol in symbols:
            results = bt.run(
                symbol,
                start,
                end,
                sentiment_score=args.sentiment,
                shared_daily_trades=shared_daily_trades,
            )
            all_results.append(results)
            bt.print_summary(results)
            if "error" in results:
                continue
            total_trades += int(results.get("total_trades", 0))
            total_pnl += float(results.get("total_pnl", 0.0))
            total_wins += int(results.get("wins", 0))
            total_losses += int(results.get("losses", 0))

        win_rate = (total_wins / total_trades) if total_trades else 0.0
        print(f"\n{'='*60}")
        print("Portfolio Summary (watchlist run)")
        print(f"{'='*60}")
        print(f"Symbols:       {', '.join(symbols)}")
        print(f"Total Trades:  {total_trades}")
        print(f"Wins/Losses:   {total_wins}/{total_losses}")
        print(f"Win Rate:      {win_rate:.1%}")
        print(f"Total P&L:     ${total_pnl:.2f}")
        if args.portfolio_limit:
            print(f"Shared dates tracked for cap: {len(shared_daily_trades or {})}")
        print(f"{'='*60}\n")
    else:
        results = bt.run(args.symbol, start, end, sentiment_score=args.sentiment)
        bt.print_summary(results)
