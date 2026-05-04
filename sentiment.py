"""FinBERT + Claude news scoring layer.

FinBERT runs on every cycle for fast headline scanning.
Claude is called only when FinBERT returns ambiguous scores (0.4-0.6 range).
Scores are cached for 5 minutes to avoid redundant API calls.
"""

import csv
import logging
import os
import time
from datetime import datetime, timezone
from typing import Dict, List, Optional, Tuple

import anthropic
from alpaca.data.historical.news import NewsClient
from alpaca.data.requests import NewsRequest

import config

# Set before any Hugging Face Hub / transformers download (authenticated rate limits)
if config.HF_TOKEN:
    os.environ["HF_TOKEN"] = config.HF_TOKEN

logger = logging.getLogger(__name__)


def _sentiment_debug_enabled() -> bool:
    """Temporary diagnostics; set env SENTIMENT_DEBUG=1 to print headline & FinBERT details."""
    return os.getenv("SENTIMENT_DEBUG", "").strip().lower() in ("1", "true", "yes")


def _sentiment_debug_csv_enabled() -> bool:
    """Append per-headline rows to sentiment_debug.csv; set SENTIMENT_DEBUG_CSV=1."""
    return os.getenv("SENTIMENT_DEBUG_CSV", "").strip().lower() in ("1", "true", "yes")


def _article_timestamp_str(article: object) -> str:
    """Best-effort ISO timestamp for logging (Alpaca news `created_at`)."""
    raw = getattr(article, "created_at", None)
    if raw is None:
        return "n/a"
    try:
        if isinstance(raw, datetime):
            dt = raw if raw.tzinfo else raw.replace(tzinfo=timezone.utc)
            return dt.astimezone(timezone.utc).isoformat()
        return str(raw)
    except Exception:
        return str(raw)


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


# Cache: symbol -> (score, timestamp)
_score_cache: Dict[str, Tuple[float, float]] = {}
CACHE_TTL_SECONDS = 300  # 5 minutes

# FinBERT is loaded lazily to avoid import-time overhead
_finbert_pipeline = None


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

    def _fetch_news(self, symbol: str, limit: int = 10) -> Tuple[List[str], List[str]]:
        """Fetch recent news headlines + timestamps for a symbol from Alpaca News API."""
        try:
            request = NewsRequest(symbols=symbol, limit=limit)
            news = self.news_client.get_news(request)
            articles = _news_articles_from_response(news)
            headlines: List[str] = []
            timestamps: List[str] = []
            for article in articles:
                h = str(getattr(article, "headline", "") or "").strip()
                if not h:
                    continue
                headlines.append(h)
                timestamps.append(_article_timestamp_str(article))
            logger.info("Fetched %d headlines for %s", len(headlines), symbol)
            return headlines, timestamps
        except Exception as e:
            logger.error("Failed to fetch news for %s: %s", symbol, e)
            return [], []

    def _score_finbert(
        self,
        headlines: List[str],
        symbol: Optional[str] = None,
        headline_timestamps: Optional[List[str]] = None,
    ) -> float:
        """Score headlines with FinBERT. Returns normalized 0-1 score."""
        pipe = _get_finbert_pipeline()
        if pipe is None or not headlines:
            return float(config.SENTIMENT_NEUTRAL_SCORE)

        try:
            threshold = float(
                config.get_config_value(symbol, "sentiment_threshold")
                if symbol
                else config.SENTIMENT_THRESHOLD
            )
            ticker = symbol or "?"
            ts_list = headline_timestamps or []

            results = pipe(
                headlines,
                truncation=True,
                max_length=512,
                return_all_scores=True,
            )
            scores: List[float] = []
            for i, result in enumerate(results):
                probs_by_label = {
                    str(item.get("label", "")).strip().lower(): float(item.get("score", 0.0))
                    for item in result
                }
                positive_prob = float(probs_by_label.get("positive", 0.0))
                negative_prob = float(probs_by_label.get("negative", 0.0))
                neutral_prob = float(probs_by_label.get("neutral", 0.0))
                score = positive_prob
                scores.append(score)
                headline = headlines[i] if i < len(headlines) else ""
                ts = ts_list[i] if i < len(ts_list) else "n/a"
                long_passed = positive_prob >= threshold
                short_passed = positive_prob <= (1.0 - threshold)
                if _sentiment_debug_csv_enabled():
                    with open("sentiment_debug.csv", "a", newline="") as f:
                        writer = csv.writer(f)
                        writer.writerow(
                            [
                                ticker,
                                ts,
                                repr(headline[:120]),
                                round(score, 4),
                                long_passed,
                            ]
                        )
                print(
                    f"[SENTIMENT] ticker={ticker} headline='{headline[:60]}' "
                    f"pos={positive_prob:.4f} neg={negative_prob:.4f} "
                    f"direction=long pass={long_passed}"
                )
                print(
                    f"[SENTIMENT] ticker={ticker} headline='{headline[:60]}' "
                    f"pos={positive_prob:.4f} neg={negative_prob:.4f} "
                    f"direction=short pass={short_passed}"
                )
            neu = float(config.SENTIMENT_NEUTRAL_SCORE)
            avg_score = sum(scores) / len(scores) if scores else neu
            if _sentiment_debug_enabled():
                th = threshold
                tag = symbol or "?"
                print(
                    f"[SENTIMENT DEBUG] ticker={tag} finbert_avg={avg_score:.4f} "
                    f"threshold={th:.4f} long_pass={avg_score > th} short_pass={avg_score < (1.0 - th)}"
                )
                for i, (h, res) in enumerate(zip(headlines, results)):
                    if i >= 3:
                        break
                    probs_by_label = {
                        str(item.get("label", "")).strip().lower(): float(item.get("score", 0.0))
                        for item in res
                    }
                    pos = float(probs_by_label.get("positive", 0.0))
                    neg = float(probs_by_label.get("negative", 0.0))
                    neu_prob = float(probs_by_label.get("neutral", 0.0))
                    print(
                        f"  finbert[{i}] pos={pos:.4f} neg={neg:.4f} neutral={neu_prob:.4f} | {h[:80]}"
                    )
            return avg_score
        except Exception as e:
            logger.error("FinBERT scoring failed: %s", e)
            return float(config.SENTIMENT_NEUTRAL_SCORE)

    def _score_claude(self, headlines: List[str], symbol: str) -> float:
        """Claude (Anthropic) fallback for ambiguous FinBERT scores (0.4-0.6 range)."""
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

    def get_sentiment(self, symbol: str) -> float:
        """Get sentiment score for a symbol (0=bearish, 0.5=neutral, 1=bullish).

        Uses cache (5min TTL), FinBERT for fast scoring, Claude for ambiguous results.
        """
        now = time.time()

        # Check cache
        if symbol in _score_cache:
            cached_score, cached_time = _score_cache[symbol]
            if now - cached_time < CACHE_TTL_SECONDS:
                logger.debug("Using cached sentiment for %s: %.2f", symbol, cached_score)
                return cached_score

        # Fetch news
        headlines, headline_ts = self._fetch_news(symbol)
        if _sentiment_debug_enabled():
            print(f"[SENTIMENT DEBUG] ticker={symbol} headline_count={len(headlines)}")
            for i, h in enumerate(headlines[:3]):
                print(f"  [{i}] {h[:80]}")
        if not headlines:
            n = float(config.SENTIMENT_NEUTRAL_SCORE)
            logger.info("No news for %s — returning neutral %.2f", symbol, n)
            _score_cache[symbol] = (n, now)
            return n

        # FinBERT scoring
        score = self._score_finbert(headlines, symbol, headline_ts)
        logger.info("FinBERT sentiment for %s: %.2f", symbol, score)

        # Claude fallback for ambiguous scores
        if 0.4 <= score <= 0.6:
            logger.info("FinBERT score ambiguous (%.2f) — calling Claude", score)
            score = self._score_claude(headlines, symbol)

        # Cache result
        _score_cache[symbol] = (score, now)
        return score

    @staticmethod
    def clear_cache() -> None:
        """Clear the sentiment score cache."""
        _score_cache.clear()
        logger.info("Sentiment cache cleared")
