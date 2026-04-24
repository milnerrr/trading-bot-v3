"""FinBERT + Claude news scoring layer.

FinBERT runs on every cycle for fast headline scanning.
Claude is called only when FinBERT returns ambiguous scores (0.4-0.6 range).
Scores are cached for 5 minutes to avoid redundant API calls.
"""

import logging
import os
import time
from typing import Dict, List, Optional, Tuple

import anthropic
from alpaca.data.historical.news import NewsClient
from alpaca.data.requests import NewsRequest

import config

# Set before any Hugging Face Hub / transformers download (authenticated rate limits)
if config.HF_TOKEN:
    os.environ["HF_TOKEN"] = config.HF_TOKEN

logger = logging.getLogger(__name__)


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


# Claude model for short numeric sentiment replies
_CLAUDE_SENTIMENT_MODEL = "claude-3-5-sonnet-20241022"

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

    def _fetch_news(self, symbol: str, limit: int = 10) -> List[str]:
        """Fetch recent news headlines for a symbol from Alpaca News API."""
        try:
            request = NewsRequest(symbols=symbol, limit=limit)
            news = self.news_client.get_news(request)
            articles = _news_articles_from_response(news)
            headlines = [
                str(article.headline).strip()
                for article in articles
                if getattr(article, "headline", None)
            ]
            logger.info("Fetched %d headlines for %s", len(headlines), symbol)
            return headlines
        except Exception as e:
            logger.error("Failed to fetch news for %s: %s", symbol, e)
            return []

    def _score_finbert(self, headlines: List[str]) -> float:
        """Score headlines with FinBERT. Returns normalized 0-1 score."""
        pipe = _get_finbert_pipeline()
        if pipe is None or not headlines:
            return 0.5  # neutral fallback

        try:
            results = pipe(headlines, truncation=True, max_length=512)
            scores: List[float] = []
            for result in results:
                label = result["label"].lower()
                confidence = result["score"]
                if label == "positive":
                    scores.append(0.5 + confidence * 0.5)
                elif label == "negative":
                    scores.append(0.5 - confidence * 0.5)
                else:
                    scores.append(0.5)
            avg_score = sum(scores) / len(scores) if scores else 0.5
            return avg_score
        except Exception as e:
            logger.error("FinBERT scoring failed: %s", e)
            return 0.5

    def _score_claude(self, headlines: List[str], symbol: str) -> float:
        """Claude (Anthropic) fallback for ambiguous FinBERT scores (0.4-0.6 range)."""
        if not self.anthropic_client:
            logger.warning("Anthropic API key not set — skipping Claude fallback")
            return 0.5

        combined = "\n".join(f"- {h}" for h in headlines)
        prompt = (
            f"You are a financial sentiment analyst. Analyze these news headlines for {symbol} "
            f"and return a single sentiment score from 0.0 (very bearish) to 1.0 (very bullish). "
            f"0.5 is neutral.\n\nHeadlines:\n{combined}\n\n"
            f"Return ONLY the numeric score, nothing else."
        )

        try:
            message = self.anthropic_client.messages.create(
                model=_CLAUDE_SENTIMENT_MODEL,
                max_tokens=10,
                temperature=0.0,
                messages=[{"role": "user", "content": prompt}],
            )
            block = message.content[0]
            if block.type != "text":
                logger.error("Claude returned non-text block type: %s", block.type)
                return 0.5
            text = block.text.strip()
            score = float(text)
            score = max(0.0, min(1.0, score))
            logger.info("Claude sentiment for %s: %.2f", symbol, score)
            return score
        except (ValueError, TypeError) as e:
            logger.error("Claude returned non-numeric response: %s", e)
            return 0.5
        except Exception as e:
            logger.error("Claude API call failed: %s", e)
            return 0.5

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
        headlines = self._fetch_news(symbol)
        if not headlines:
            logger.info("No news for %s — returning neutral 0.5", symbol)
            _score_cache[symbol] = (0.5, now)
            return 0.5

        # FinBERT scoring
        score = self._score_finbert(headlines)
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
