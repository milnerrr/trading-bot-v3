"""Equivalence: sliding-window eligibility vs full scan (backtest optimization)."""

from datetime import datetime, timedelta, timezone

from sentiment import NewsArticle, articles_eligible_in_window


def _sliding_eligible(
    sorted_corpus: list[NewsArticle], now: datetime, window_hours: float
) -> list[NewsArticle]:
    n = len(sorted_corpus)
    lo = hi = 0
    start = now - timedelta(hours=window_hours)
    while lo < n and sorted_corpus[lo].published_at and sorted_corpus[lo].published_at < start:
        lo += 1
    while hi < n and sorted_corpus[hi].published_at and sorted_corpus[hi].published_at <= now:
        hi += 1
    return sorted_corpus[lo:hi]


def test_sliding_window_matches_bruteforce():
    t0 = datetime(2024, 6, 15, 14, 0, tzinfo=timezone.utc)
    articles = [
        NewsArticle("old", "http://a", t0 - timedelta(hours=12)),
        NewsArticle("in1", "http://b", t0 - timedelta(hours=2)),
        NewsArticle("future", "http://c", t0 + timedelta(hours=1)),
    ]
    sorted_c = sorted((a for a in articles if a.published_at), key=lambda x: x.published_at)
    wh = 8.0

    for hours in (0, 1, 3, 6, 9):
        now = t0 + timedelta(hours=hours)
        brute = articles_eligible_in_window(articles, now, wh)
        slide = _sliding_eligible(sorted_c, now, wh)
        assert {a.headline for a in brute} == {a.headline for a in slide}
