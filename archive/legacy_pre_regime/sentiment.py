"""FinBERT + Claude news scoring layer.

Per-article scores are cached on disk (SQLite, URL-hash key) with a TTL so the same
story is not rescored after redeploy. Only articles whose published_at falls within a
rolling window contribute to the ticker aggregate. No eligible articles → neutral 0.5
with no FinBERT or Claude calls.
"""

from __future__ import annotations

import csv
import hashlib
import logging
import os
import sqlite3
import threading
import time
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Dict, List, Optional, Tuple

import anthropic
from alpaca.data.historical.news import NewsClient
from alpaca.data.requests import NewsRequest

import config

# Set before any Hugging Face Hub / transformers download (authenticated rate limits)
if config.HF_TOKEN:
    os.environ["HF_TOKEN"] = config.HF_TOKEN

logger = logging.getLogger(__name__)

# FinBERT is loaded lazily to avoid import-time overhead
_finbert_pipeline = None


@dataclass(frozen=True)
class NewsArticle:
    headline: str
    url: str
    published_at: Optional[datetime]


@dataclass
class ArticleCacheEntry:
    score: float
    label: str
    scored_at: float
    published_at_iso: str


def article_cache_key(url: str, headline: str, published_at: datetime) -> str:
    """Stable dedup key: SHA-256 of URL, or fallback when URL is missing."""
    u = (url or "").strip()
    if u:
        return hashlib.sha256(u.encode("utf-8")).hexdigest()
    pub = published_at.astimezone(timezone.utc).isoformat()
    payload = f"no_url|{headline}|{pub}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def parse_article_published_at(article: object) -> Optional[datetime]:
    """Parse Alpaca news ``created_at`` to timezone-aware UTC datetime."""
    raw = getattr(article, "created_at", None)
    if raw is None:
        return None
    if isinstance(raw, datetime):
        dt = raw if raw.tzinfo else raw.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)
    if isinstance(raw, str):
        try:
            s = raw.strip().replace("Z", "+00:00")
            dt = datetime.fromisoformat(s)
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            return dt.astimezone(timezone.utc)
        except ValueError:
            return None
    return None


def articles_eligible_in_window(
    articles: List[NewsArticle],
    now: datetime,
    window_hours: float,
) -> List[NewsArticle]:
    """Articles with published_at in [now - window, now] (UTC)."""
    if window_hours <= 0:
        return []
    start = now - timedelta(hours=window_hours)
    out: List[NewsArticle] = []
    for a in articles:
        if a.published_at is None:
            continue
        pub = a.published_at
        if pub > now or pub < start:
            continue
        out.append(a)
    return out


class ArticleSentimentStore:
    """SQLite-backed article sentiment cache with debounced writes."""

    def __init__(self, path: str) -> None:
        self._path = path
        self._lock = threading.RLock()
        self._entries: Dict[str, ArticleCacheEntry] = {}
        self._timer: Optional[threading.Timer] = None
        self._load()

    def _connect(self) -> sqlite3.Connection:
        abs_path = os.path.abspath(self._path)
        parent = os.path.dirname(abs_path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        conn = sqlite3.connect(abs_path)
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS article_sentiment (
                url_hash TEXT PRIMARY KEY,
                score REAL NOT NULL,
                label TEXT NOT NULL,
                scored_at REAL NOT NULL,
                published_at TEXT NOT NULL
            )
            """
        )
        conn.commit()
        return conn

    def _load(self) -> None:
        if not os.path.isfile(self._path):
            return
        try:
            conn = self._connect()
            try:
                cur = conn.execute(
                    "SELECT url_hash, score, label, scored_at, published_at FROM article_sentiment"
                )
                ttl_sec = config.SENTIMENT_ARTICLE_CACHE_TTL_HOURS * 3600.0
                now = time.time()
                rows = []
                for row in cur.fetchall():
                    h, score, label, scored_at, pub_iso = row
                    if now - float(scored_at) > ttl_sec:
                        continue
                    rows.append(
                        (
                            str(h),
                            ArticleCacheEntry(
                                score=float(score),
                                label=str(label),
                                scored_at=float(scored_at),
                                published_at_iso=str(pub_iso),
                            ),
                        )
                    )
                with self._lock:
                    for h, entry in rows:
                        self._entries[h] = entry
            finally:
                conn.close()
        except Exception as e:
            logger.warning("Could not load sentiment article cache from %s: %s", self._path, e)

    def get_valid(self, url_hash: str) -> Optional[ArticleCacheEntry]:
        ttl_sec = config.SENTIMENT_ARTICLE_CACHE_TTL_HOURS * 3600.0
        now = time.time()
        with self._lock:
            ent = self._entries.get(url_hash)
            if ent is None:
                return None
            if now - ent.scored_at > ttl_sec:
                del self._entries[url_hash]
                self._schedule_persist()
                return None
            return ent

    def put(
        self,
        url_hash: str,
        score: float,
        label: str,
        scored_at: float,
        published_at: datetime,
    ) -> None:
        pub_iso = published_at.astimezone(timezone.utc).isoformat()
        with self._lock:
            self._entries[url_hash] = ArticleCacheEntry(
                score=score,
                label=label,
                scored_at=scored_at,
                published_at_iso=pub_iso,
            )
            self._schedule_persist()

    def _schedule_persist(self) -> None:
        interval = max(1.0, float(config.SENTIMENT_CACHE_FLUSH_INTERVAL_SEC))

        def fire() -> None:
            try:
                self.persist()
            except Exception:
                logger.exception("Debounced sentiment article cache persist failed")

        with self._lock:
            if self._timer is not None:
                self._timer.cancel()
            self._timer = threading.Timer(interval, fire)
            self._timer.daemon = True
            self._timer.start()

    def persist(self) -> None:
        """Write all entries to SQLite (full replace)."""
        with self._lock:
            if self._timer is not None:
                self._timer.cancel()
                self._timer = None
            snapshot = dict(self._entries)

        conn = self._connect()
        try:
            conn.execute("DELETE FROM article_sentiment")
            ttl_sec = config.SENTIMENT_ARTICLE_CACHE_TTL_HOURS * 3600.0
            now = time.time()
            rows = []
            for h, ent in snapshot.items():
                if now - ent.scored_at > ttl_sec:
                    continue
                rows.append((h, ent.score, ent.label, ent.scored_at, ent.published_at_iso))
            conn.executemany(
                "INSERT INTO article_sentiment (url_hash, score, label, scored_at, published_at) "
                "VALUES (?, ?, ?, ?, ?)",
                rows,
            )
            conn.commit()
        finally:
            conn.close()

    def clear_memory(self) -> None:
        with self._lock:
            self._entries.clear()
            if self._timer is not None:
                self._timer.cancel()
                self._timer = None

    def clear_disk(self) -> None:
        self.clear_memory()
        try:
            if os.path.isfile(self._path):
                os.remove(self._path)
        except OSError as e:
            logger.warning("Could not remove sentiment cache file %s: %s", self._path, e)


_article_store: Optional[ArticleSentimentStore] = None
_article_store_lock = threading.RLock()


def get_article_store() -> ArticleSentimentStore:
    global _article_store
    with _article_store_lock:
        if _article_store is None:
            _article_store = ArticleSentimentStore(config.SENTIMENT_ARTICLE_CACHE_PATH)
        return _article_store


def flush_article_sentiment_cache() -> None:
    """Persist article cache to disk (call on shutdown)."""
    global _article_store
    with _article_store_lock:
        if _article_store is not None:
            _article_store.persist()


def _sentiment_debug_enabled() -> bool:
    return os.getenv("SENTIMENT_DEBUG", "").strip().lower() in ("1", "true", "yes")


def _sentiment_debug_csv_enabled() -> bool:
    return os.getenv("SENTIMENT_DEBUG_CSV", "").strip().lower() in ("1", "true", "yes")


def _news_articles_from_response(news: object) -> List[object]:
    """Normalize alpaca-py NewsSet (and similar) to a list of article objects with .headline."""
    if news is None:
        return []
    articles = getattr(news, "news", None)
    if articles is not None:
        return list(articles)
    data = getattr(news, "data", None)
    if isinstance(data, dict):
        inner = data.get("news")
        if inner is not None:
            return list(inner)
    return []


def _get_finbert_pipeline():
    """Lazy-load the FinBERT sentiment pipeline."""
    global _finbert_pipeline
    if _finbert_pipeline is None:
        try:
            from transformers import pipeline

            _finbert_pipeline = pipeline(
                "sentiment-analysis",
                model="ProsusAI/finbert",
                tokenizer="ProsusAI/finbert",
            )
            logger.info("FinBERT model loaded successfully")
        except Exception as e:
            logger.error("Failed to load FinBERT: %s", e)
            return None
    return _finbert_pipeline


class SentimentAnalyzer:
    """Scores news sentiment for trading symbols using FinBERT + Claude fallback."""

    def __init__(self) -> None:
        self.news_client = NewsClient(
            api_key=config.ALPACA_KEY,
            secret_key=config.ALPACA_SECRET,
        )
        self.anthropic_client: Optional[anthropic.Anthropic] = None
        if config.ANTHROPIC_KEY:
            self.anthropic_client = anthropic.Anthropic(api_key=config.ANTHROPIC_KEY)
        self._article_store = get_article_store()

    def _fetch_news_articles(self, symbol: str, limit: int = 10) -> List[NewsArticle]:
        """Fetch recent news for a symbol from Alpaca News API."""
        try:
            request = NewsRequest(symbols=symbol, limit=limit)
            news = self.news_client.get_news(request)
            raw_list = _news_articles_from_response(news)
            out: List[NewsArticle] = []
            for article in raw_list:
                h = str(getattr(article, "headline", "") or "").strip()
                if not h:
                    continue
                url = str(getattr(article, "url", "") or "").strip()
                pub = parse_article_published_at(article)
                out.append(NewsArticle(headline=h, url=url, published_at=pub))
            logger.info("Fetched %d articles for %s", len(out), symbol)
            return out
        except Exception as e:
            logger.error("Failed to fetch news for %s: %s", symbol, e)
            return []

    def _finbert_normalized_batch(
        self,
        headlines: List[str],
        symbol: Optional[str],
        headline_timestamps: Optional[List[str]],
    ) -> List[Tuple[float, str, float]]:
        """Return list of (normalized_sentiment_score, label, raw_model_score)."""
        pipe = _get_finbert_pipeline()
        if pipe is None or not headlines:
            return []

        threshold = float(
            config.get_config_value(symbol, "sentiment_threshold")
            if symbol
            else config.SENTIMENT_THRESHOLD
        )
        ticker = symbol or "?"
        ts_list = headline_timestamps or []

        results = pipe(headlines, truncation=True, max_length=512)
        out: List[Tuple[float, str, float]] = []
        for i, result in enumerate(results):
            label = str(result["label"]).strip().lower()
            raw_score = float(result["score"])
            headline = headlines[i] if i < len(headlines) else ""
            ts = ts_list[i] if i < len(ts_list) else "n/a"

            long_passed = label == "positive" and raw_score >= threshold
            short_passed = label == "negative" and raw_score >= threshold

            if long_passed:
                sentiment_value = 1.0
            elif short_passed:
                sentiment_value = 0.0
            else:
                sentiment_value = float(config.SENTIMENT_NEUTRAL_SCORE)

            out.append((sentiment_value, label, raw_score))

            if _sentiment_debug_csv_enabled():
                with open("sentiment_debug.csv", "a", newline="") as f:
                    writer = csv.writer(f)
                    writer.writerow(
                        [
                            ticker,
                            ts,
                            repr(headline[:120]),
                            round(raw_score, 4),
                            long_passed,
                        ]
                    )
            print(
                f"[SENTIMENT] ticker={ticker} direction=long headline='{headline[:60]}' "
                f"label={label} score={raw_score:.4f} threshold={threshold:.4f} "
                f"pass={long_passed}"
            )
            print(
                f"[SENTIMENT] ticker={ticker} direction=short headline='{headline[:60]}' "
                f"label={label} score={raw_score:.4f} threshold={threshold:.4f} "
                f"pass={short_passed}"
            )
        return out

    def _score_finbert(
        self,
        headlines: List[str],
        symbol: Optional[str] = None,
        headline_timestamps: Optional[List[str]] = None,
    ) -> float:
        """Score headlines with FinBERT. Returns normalized 0-1 aggregate."""
        batch = self._finbert_normalized_batch(headlines, symbol, headline_timestamps)
        if not batch:
            return float(config.SENTIMENT_NEUTRAL_SCORE)
        neu = float(config.SENTIMENT_NEUTRAL_SCORE)
        scores = [b[0] for b in batch]
        avg_score = sum(scores) / len(scores)

        if _sentiment_debug_enabled():
            th = float(
                config.get_config_value(symbol, "sentiment_threshold")
                if symbol
                else config.SENTIMENT_THRESHOLD
            )
            tag = symbol or "?"
            print(
                f"[SENTIMENT DEBUG] ticker={tag} finbert_avg={avg_score:.4f} "
                f"threshold={th:.4f} long_pass={avg_score > th} short_pass={avg_score < (1.0 - th)}"
            )
            for i, h in enumerate(headlines[:3]):
                if i < len(batch):
                    lbl = batch[i][1]
                    sc = batch[i][2]
                    print(f"  finbert[{i}] label={lbl} score={sc:.4f} | {h[:80]}")
        return avg_score

    def _score_claude(self, headlines: List[str], symbol: str) -> float:
        """Claude (Anthropic) fallback for ambiguous aggregate scores (0.4-0.6 range)."""
        if not self.anthropic_client:
            logger.warning("Anthropic API key not set — skipping Claude fallback")
            return float(config.SENTIMENT_NEUTRAL_SCORE)

        combined = "\n".join(f"- {h}" for h in headlines)
        prompt = (
            f"You are a financial sentiment analyst. Analyze these news headlines for {symbol} "
            f"and return a single sentiment score from 0.0 (very bearish) to 1.0 (very bullish). "
            f"0.5 is neutral.\n\nHeadlines:\n{combined}\n\n"
            f"Return ONLY the numeric score, nothing else."
        )

        try:
            message = self.anthropic_client.messages.create(
                model=config.ANTHROPIC_SENTIMENT_MODEL,
                max_tokens=10,
                temperature=0.0,
                messages=[{"role": "user", "content": prompt}],
            )
            block = message.content[0]
            if block.type != "text":
                logger.error("Claude returned non-text block type: %s", block.type)
                return float(config.SENTIMENT_NEUTRAL_SCORE)
            text = block.text.strip()
            score = float(text)
            score = max(0.0, min(1.0, score))
            logger.info("Claude sentiment for %s: %.2f", symbol, score)
            return score
        except (ValueError, TypeError) as e:
            logger.error("Claude returned non-numeric response: %s", e)
            return float(config.SENTIMENT_NEUTRAL_SCORE)
        except Exception as e:
            logger.error("Claude API call failed: %s", e)
            return float(config.SENTIMENT_NEUTRAL_SCORE)

    def aggregate_sentiment_for_eligible(
        self,
        symbol: str,
        eligible: List[NewsArticle],
        *,
        use_claude: bool = True,
    ) -> float:
        """FinBERT + SQLite cache + mean (+ optional Claude) for a fixed eligible article list.

        Call after filtering to the rolling publication window (see :func:`articles_eligible_in_window`).
        """
        neu = float(config.SENTIMENT_NEUTRAL_SCORE)
        if not eligible:
            return neu

        scored_at_ts = time.time()
        merged_scores: List[float] = [0.0] * len(eligible)
        need_indices: List[int] = []
        for i, art in enumerate(eligible):
            assert art.published_at is not None
            key = article_cache_key(art.url, art.headline, art.published_at)
            cached = self._article_store.get_valid(key)
            if cached is not None:
                merged_scores[i] = cached.score
            else:
                need_indices.append(i)

        if need_indices:
            miss_headlines = [eligible[j].headline for j in need_indices]
            miss_ts = [_article_timestamp_str_from_dt(eligible[j].published_at) for j in need_indices]
            batch = self._finbert_normalized_batch(miss_headlines, symbol, miss_ts)
            if len(batch) != len(need_indices):
                logger.warning(
                    "FinBERT batch length mismatch for %s (%d vs %d) — using neutral for misses",
                    symbol,
                    len(batch),
                    len(need_indices),
                )
                batch = [(neu, "neutral", 0.0)] * len(need_indices)

            for k, j in enumerate(need_indices):
                sentiment_value, label, _ = batch[k]
                art = eligible[j]
                assert art.published_at is not None
                key = article_cache_key(art.url, art.headline, art.published_at)
                self._article_store.put(
                    key,
                    sentiment_value,
                    label,
                    scored_at_ts,
                    art.published_at,
                )
                merged_scores[j] = sentiment_value

        avg_score = sum(merged_scores) / len(merged_scores)
        logger.debug("FinBERT aggregate (in-window) for %s: %.2f", symbol, avg_score)

        if use_claude and 0.4 <= avg_score <= 0.6:
            logger.debug("Aggregate ambiguous (%.2f) — calling Claude", avg_score)
            in_window_headlines = [a.headline for a in eligible]
            avg_score = self._score_claude(in_window_headlines, symbol)

        return avg_score

    def compute_sentiment(
        self,
        symbol: str,
        raw_articles: List[NewsArticle],
        now: datetime,
        *,
        use_claude: bool = True,
    ) -> float:
        """Same aggregation as live: rolling ``published_at`` window, URL article cache, mean, Claude if ambiguous.

        Use bar timestamp as ``now`` when replaying a backtest so the relevance window matches live logic.
        """
        neu = float(config.SENTIMENT_NEUTRAL_SCORE)
        if now.tzinfo is None:
            now_utc = now.replace(tzinfo=timezone.utc)
        else:
            now_utc = now.astimezone(timezone.utc)

        eligible = articles_eligible_in_window(
            raw_articles,
            now_utc,
            float(config.SENTIMENT_ROLLING_WINDOW_HOURS),
        )
        if not eligible:
            logger.debug(
                "No eligible news in %.1fh window as of %s for %s — neutral %.2f",
                config.SENTIMENT_ROLLING_WINDOW_HOURS,
                now_utc.isoformat(),
                symbol,
                neu,
            )
            return neu

        return self.aggregate_sentiment_for_eligible(symbol, eligible, use_claude=use_claude)

    def get_sentiment(self, symbol: str) -> float:
        """Fetch latest headlines from Alpaca, then aggregate with :meth:`compute_sentiment`."""
        neu = float(config.SENTIMENT_NEUTRAL_SCORE)
        raw_articles = self._fetch_news_articles(symbol)
        if _sentiment_debug_enabled():
            print(f"[SENTIMENT DEBUG] ticker={symbol} raw_article_count={len(raw_articles)}")
            for i, a in enumerate(raw_articles[:3]):
                print(f"  [{i}] {a.headline[:80]}")

        if not raw_articles:
            logger.info("No news for %s — returning neutral %.2f", symbol, neu)
            return neu

        now_wall = datetime.now(timezone.utc)
        eligible_preview = articles_eligible_in_window(
            raw_articles,
            now_wall,
            float(config.SENTIMENT_ROLLING_WINDOW_HOURS),
        )
        if not eligible_preview:
            logger.info(
                "No eligible news in %.1fh window for %s — returning neutral %.2f",
                config.SENTIMENT_ROLLING_WINDOW_HOURS,
                symbol,
                neu,
            )
            return neu

        score = self.compute_sentiment(symbol, raw_articles, now_wall, use_claude=True)
        logger.info("Sentiment for %s: %.2f", symbol, score)
        return score

    def flush_article_cache(self) -> None:
        """Force persistence of the shared article cache (e.g. on shutdown)."""
        self._article_store.persist()

    @staticmethod
    def clear_cache() -> None:
        """Clear article cache in memory and persist empty state to SQLite."""
        store = get_article_store()
        store.clear_memory()
        store.persist()
        logger.info("Sentiment article cache cleared")


def _article_timestamp_str_from_dt(dt: Optional[datetime]) -> str:
    if dt is None:
        return "n/a"
    return dt.astimezone(timezone.utc).isoformat()


def clear_article_cache_memory_and_disk() -> None:
    """Clear persisted article cache completely (testing / admin)."""
    get_article_store().clear_disk()
