"""Tests for backtest historical news corpus JSON helpers."""

from datetime import datetime, timezone

from backtester import _deserialize_news_corpus, _serialize_news_corpus
from sentiment import NewsArticle


def test_serialize_deserialize_news_corpus_roundtrip():
    pub = datetime(2024, 6, 1, 15, 30, tzinfo=timezone.utc)
    corpus = [
        NewsArticle("Headline A", "https://example.com/a", pub),
        NewsArticle("No URL row", "", pub),
    ]
    rows = _serialize_news_corpus(corpus)
    back = _deserialize_news_corpus(rows)
    assert len(back) == 2
    assert back[0].headline == "Headline A"
    assert back[0].url == "https://example.com/a"
    assert back[0].published_at == pub
    assert back[1].headline == "No URL row"
    assert back[1].published_at == pub
