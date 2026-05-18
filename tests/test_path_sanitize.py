"""Tests for filesystem-safe path component helpers."""

from __future__ import annotations

from pathlib import Path

import pytest

from path_sanitize import sanitize_path_component


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("BTC/USD", "BTC_USD"),
        ("ETH\\USDT", "ETH_USDT"),
        ("foo:bar", "foo_bar"),
        ("a*b?c", "a_b_c"),
        ("x|y", "x_y"),
        ("", "unknown"),
        ("   ", "unknown"),
        ("..", "unknown"),
    ],
)
def test_sanitize_path_component(raw: str, expected: str) -> None:
    assert sanitize_path_component(raw) == expected


def test_crypto_pair_path_is_single_component(tmp_path) -> None:
    sym = "BTC/USD"
    safe = sanitize_path_component(sym.upper())
    out = tmp_path / f"20260101_000000_{safe}"
    assert out.name == "20260101_000000_BTC_USD"
    assert out.parent == tmp_path
    assert len(out.parts) == len(tmp_path.parts) + 1


def test_bar_cache_key_filename_has_no_slashes() -> None:
    pytest.importorskip("pandas")
    from datetime import datetime, timezone

    from backtest.bar_cache import BarCacheKey

    key = BarCacheKey(
        symbol="BTC/USD",
        timeframe="1Day",
        start=datetime(2020, 1, 1, tzinfo=timezone.utc),
        end=datetime(2020, 1, 2, tzinfo=timezone.utc),
        feed=None,
    )
    name = key.filename()
    assert "/" not in name
    assert "\\" not in name
    p = Path("cache") / name
    assert p.name == name
