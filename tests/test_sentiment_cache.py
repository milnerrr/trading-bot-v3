"""Unit tests for sentiment article cache, rolling window, and persistence."""

import time
from datetime import datetime, timedelta, timezone
from unittest.mock import MagicMock, patch

import pytest

import config
import sentiment


def test_article_cache_key_url_vs_fallback():
    pub = datetime(2025, 1, 15, 14, 0, tzinfo=timezone.utc)
    k1 = sentiment.article_cache_key("https://a.com/x", "Same headline", pub)
    k2 = sentiment.article_cache_key("https://b.com/y", "Same headline", pub)
    assert k1 != k2

    k3 = sentiment.article_cache_key("", "h", pub)
    k4 = sentiment.article_cache_key("", "h", pub)
    assert k3 == k4


def test_articles_eligible_in_window():
    now = datetime(2025, 1, 15, 18, 0, tzinfo=timezone.utc)
    inside = datetime(2025, 1, 15, 15, 0, tzinfo=timezone.utc)
    too_old = datetime(2025, 1, 15, 8, 0, tzinfo=timezone.utc)
    future = datetime(2025, 1, 15, 19, 0, tzinfo=timezone.utc)
    rows = [
        sentiment.NewsArticle("a", "https://x", inside),
        sentiment.NewsArticle("b", "https://y", too_old),
        sentiment.NewsArticle("c", "https://z", future),
        sentiment.NewsArticle("d", "https://q", None),
    ]
    el = sentiment.articles_eligible_in_window(rows, now, window_hours=6.0)
    assert len(el) == 1
    assert el[0].headline == "a"


def test_store_persist_roundtrip(tmp_path, monkeypatch):
    path = str(tmp_path / "s.sqlite")
    monkeypatch.setattr(sentiment, "_article_store", None)
    monkeypatch.setattr(config, "SENTIMENT_ARTICLE_CACHE_PATH", path)

    s1 = sentiment.ArticleSentimentStore(path)
    pub = datetime(2025, 3, 1, 12, 0, tzinfo=timezone.utc)
    s1.put(
        "abchash",
        0.75,
        "positive",
        time.time(),
        pub,
    )
    s1.persist()

    monkeypatch.setattr(sentiment, "_article_store", None)
    s2 = sentiment.ArticleSentimentStore(path)
    monkeypatch.setattr(config, "SENTIMENT_ARTICLE_CACHE_TTL_HOURS", 48.0)
    got = s2.get_valid("abchash")
    assert got is not None
    assert abs(got.score - 0.75) < 1e-9
    assert got.label == "positive"


def test_get_sentiment_no_news_no_claude(monkeypatch, tmp_path):
    monkeypatch.setattr(sentiment, "_article_store", None)
    monkeypatch.setattr(
        config, "SENTIMENT_ARTICLE_CACHE_PATH", str(tmp_path / "c.sqlite")
    )
    an = sentiment.SentimentAnalyzer()
    mock_claude = MagicMock()
    an.anthropic_client = MagicMock()
    an.anthropic_client.messages.create = mock_claude

    with patch.object(an, "_fetch_news_articles", return_value=[]):
        score = an.get_sentiment("NVDA")

    assert score == pytest.approx(config.SENTIMENT_NEUTRAL_SCORE)
    mock_claude.assert_not_called()


def test_get_sentiment_empty_window_no_claude(monkeypatch, tmp_path):
    monkeypatch.setattr(sentiment, "_article_store", None)
    monkeypatch.setattr(config, "SENTIMENT_ROLLING_WINDOW_HOURS", 6.0)
    monkeypatch.setattr(
        config, "SENTIMENT_ARTICLE_CACHE_PATH", str(tmp_path / "d.sqlite")
    )
    old = datetime.now(timezone.utc) - timedelta(days=2)
    an = sentiment.SentimentAnalyzer()
    an.anthropic_client = MagicMock()
    mock_claude = an.anthropic_client.messages.create

    with patch.object(
        an,
        "_fetch_news_articles",
        return_value=[
            sentiment.NewsArticle("old", "https://old", old),
        ],
    ):
        score = an.get_sentiment("AAPL")

    assert score == pytest.approx(config.SENTIMENT_NEUTRAL_SCORE)
    mock_claude.assert_not_called()
