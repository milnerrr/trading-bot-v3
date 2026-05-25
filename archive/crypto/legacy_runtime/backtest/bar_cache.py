"""On-disk cache for backtest OHLCV downloads.

Keyed by (symbol, timeframe, start, end, feed, market). Stores Parquet when pyarrow is
installed, otherwise falls back to CSV. Designed to be safe across runs:

- Missing pyarrow falls back to CSV transparently.
- A cache hit returns the same DataFrame schema the fetcher would have built
  (UTC timestamp index, ``open/high/low/close/volume`` float columns).
- ``force_refresh=True`` ignores any existing entry and overwrites on write.
- If the requested directory cannot be created (locked iCloud parent, read-only
  mount, etc.), ``BarCache`` silently falls back to a user-cache path and then
  to ``/tmp``; it disables itself only if none of the fallbacks succeed. Use
  ``BarCache.resolve_default_dir(...)`` to inspect the chosen path.
"""

from __future__ import annotations

import hashlib
import logging
import os
import tempfile
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Iterable, List, Optional

import pandas as pd

from path_sanitize import sanitize_path_component

logger = logging.getLogger(__name__)


def _candidate_fallback_dirs(preferred: Path) -> List[Path]:
    """Ordered fallbacks if ``preferred`` cannot be created/written.

    1. The preferred path (project-relative or user-supplied).
    2. ``$XDG_CACHE_HOME/trading-bot-v3/backtest_cache`` (or ``~/.cache/...``).
    3. ``$TMPDIR/trading-bot-v3-backtest-cache``.
    """
    out: List[Path] = [preferred]
    xdg = os.environ.get("XDG_CACHE_HOME")
    if xdg:
        out.append(Path(xdg) / "trading-bot-v3" / "backtest_cache")
    else:
        out.append(Path.home() / ".cache" / "trading-bot-v3" / "backtest_cache")
    out.append(Path(tempfile.gettempdir()) / "trading-bot-v3-backtest-cache")
    return out


def _try_make_writable(path: Path) -> bool:
    """Return True iff ``path`` exists (or can be created) and is writable."""
    try:
        path.mkdir(parents=True, exist_ok=True)
    except (PermissionError, OSError):
        return False
    if not os.access(path, os.W_OK):
        return False
    return True


try:  # pragma: no cover - import guarded by fallback
    import pyarrow  # noqa: F401

    _PARQUET_AVAILABLE = True
except Exception:
    _PARQUET_AVAILABLE = False


def _ts_token(ts: datetime) -> str:
    if isinstance(ts, str):
        return ts
    return pd.Timestamp(ts).strftime("%Y%m%dT%H%M%S")


def _feed_token(feed: object) -> str:
    if feed is None:
        return "auto"
    name = getattr(feed, "name", None) or getattr(feed, "value", None) or str(feed)
    return str(name).lower()


@dataclass(frozen=True)
class BarCacheKey:
    symbol: str
    timeframe: str
    start: datetime
    end: datetime
    feed: object = None
    # Disambiguate stock vs crypto caches (same symbol string could theoretically clash).
    market: str = "equities"

    def filename(self) -> str:
        raw = (
            f"{self.symbol.upper()}|{self.timeframe}|{_ts_token(self.start)}|"
            f"{_ts_token(self.end)}|{_feed_token(self.feed)}|{str(self.market).lower()}"
        )
        digest = hashlib.sha1(raw.encode("utf-8")).hexdigest()[:10]
        sym_safe = sanitize_path_component(self.symbol.upper())
        tf_safe = sanitize_path_component(self.timeframe)
        return (
            f"{sym_safe}_{tf_safe}_{_ts_token(self.start)}_"
            f"{_ts_token(self.end)}_{_feed_token(self.feed)}_{digest}"
        )


class BarCache:
    """File-backed cache. ``read`` returns ``None`` on miss.

    The constructor never raises on directory creation. If neither the
    requested ``cache_dir`` nor any fallback can be made writable, the cache
    is silently disabled (``self.enabled = False``) and read/write become
    no-ops. The effective directory is recorded in ``self.cache_dir`` and the
    fact that a fallback was used in ``self.fallback_used``.
    """

    def __init__(
        self,
        cache_dir: str | Path,
        *,
        enabled: bool = True,
        allow_fallback: bool = True,
    ) -> None:
        requested = Path(cache_dir).expanduser()
        self.requested_dir = requested
        self.cache_dir = requested
        self.enabled = bool(enabled)
        self.fallback_used: bool = False

        if not self.enabled:
            return

        candidates: Iterable[Path] = (
            _candidate_fallback_dirs(requested) if allow_fallback else (requested,)
        )
        chosen: Optional[Path] = None
        for cand in candidates:
            if _try_make_writable(cand):
                chosen = cand
                break
            logger.warning(
                "bar_cache: directory not writable, trying fallback: %s", cand,
            )

        if chosen is None:
            logger.warning(
                "bar_cache: no writable cache dir found (requested=%s); disabling cache",
                requested,
            )
            self.enabled = False
            return

        if chosen != requested:
            self.fallback_used = True
            logger.warning(
                "bar_cache: requested dir %s not writable; using fallback %s",
                requested, chosen,
            )
        self.cache_dir = chosen

    @staticmethod
    def resolve_default_dir(preferred: str | Path) -> Path:
        """Return the first writable candidate without side effects beyond
        creating that one directory. Useful for logging the effective path
        without instantiating a full ``BarCache``.
        """
        for cand in _candidate_fallback_dirs(Path(preferred).expanduser()):
            if _try_make_writable(cand):
                return cand
        return Path(preferred).expanduser()

    # ------------------------------------------------------------------
    def _paths(self, key: BarCacheKey) -> tuple[Path, Path]:
        base = self.cache_dir / key.filename()
        return base.with_suffix(".parquet"), base.with_suffix(".csv")

    def read(self, key: BarCacheKey) -> Optional[pd.DataFrame]:
        if not self.enabled:
            return None
        parquet_path, csv_path = self._paths(key)
        if _PARQUET_AVAILABLE and parquet_path.exists():
            try:
                df = pd.read_parquet(parquet_path)
                logger.info(
                    "bar_cache hit: %s timeframe=%s rows=%d path=%s",
                    key.symbol, key.timeframe, len(df), parquet_path.name,
                )
                return self._normalize(df)
            except Exception as exc:  # pragma: no cover - corrupt file fallback
                logger.warning("bar_cache parquet read failed: %s", exc)
        if csv_path.exists():
            try:
                df = pd.read_csv(csv_path)
                logger.info(
                    "bar_cache hit: %s timeframe=%s rows=%d path=%s",
                    key.symbol, key.timeframe, len(df), csv_path.name,
                )
                return self._normalize(df)
            except Exception as exc:  # pragma: no cover
                logger.warning("bar_cache csv read failed: %s", exc)
        logger.info(
            "bar_cache miss: %s timeframe=%s start=%s end=%s feed=%s",
            key.symbol, key.timeframe, _ts_token(key.start), _ts_token(key.end),
            _feed_token(key.feed),
        )
        return None

    def write(self, key: BarCacheKey, df: pd.DataFrame) -> None:
        if not self.enabled or df is None or df.empty:
            return
        parquet_path, csv_path = self._paths(key)
        out = df.copy()
        if isinstance(out.index, pd.DatetimeIndex):
            out = out.reset_index()
        if _PARQUET_AVAILABLE:
            try:
                out.to_parquet(parquet_path, index=False)
                logger.info(
                    "bar_cache write: %s rows=%d path=%s", key.symbol, len(out), parquet_path.name
                )
                return
            except Exception as exc:  # pragma: no cover
                logger.warning("bar_cache parquet write failed: %s — falling back to CSV", exc)
        try:
            out.to_csv(csv_path, index=False)
            logger.info(
                "bar_cache write: %s rows=%d path=%s", key.symbol, len(out), csv_path.name
            )
        except Exception as exc:  # pragma: no cover
            logger.warning("bar_cache csv write failed: %s", exc)

    # ------------------------------------------------------------------
    @staticmethod
    def _normalize(df: pd.DataFrame) -> pd.DataFrame:
        if df is None or df.empty:
            return df
        cols = {str(c).lower(): c for c in df.columns}
        if "timestamp" in cols:
            df = df.copy()
            df = df.rename(columns={cols["timestamp"]: "timestamp"})
            df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
            df = df.sort_values("timestamp").set_index("timestamp")
        elif not isinstance(df.index, pd.DatetimeIndex):
            df = df.copy()
            df.index = pd.to_datetime(df.index, utc=True)
        keep = [c for c in ("open", "high", "low", "close", "volume") if c in df.columns]
        if keep:
            df = df[keep].astype(float)
        if df.index.tz is None:
            df.index = df.index.tz_localize("UTC")
        return df
