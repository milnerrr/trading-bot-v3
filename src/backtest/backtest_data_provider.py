"""Historical data provider for deterministic backtest replays."""

from __future__ import annotations

import logging
import warnings
from dataclasses import dataclass
from datetime import date, datetime, time
from pathlib import Path
from typing import Any

import pandas as pd
import pytz


LOGGER = logging.getLogger(__name__)
NY_TZ = pytz.timezone("America/New_York")
REGULAR_OPEN = time(9, 30)
REGULAR_CLOSE = time(16, 0)


def _as_date(value: Any) -> date:
    if isinstance(value, date) and not isinstance(value, datetime):
        return value
    if isinstance(value, datetime):
        return value.date()
    return pd.Timestamp(value).date()


def _resolve_path(path_value: str | None) -> Path:
    if not path_value:
        raise ValueError("Missing data path in backtest config")
    path = Path(path_value).expanduser()
    return path if path.is_absolute() else (Path.cwd() / path)


@dataclass
class _DataFrames:
    minute: pd.DataFrame
    daily: pd.DataFrame
    vix_daily: pd.DataFrame


class BacktestDataProvider:
    """Loads minute/daily/VIX data and exposes no-look-ahead accessors."""

    def __init__(self, config: dict) -> None:
        self.config = config
        self._frames: _DataFrames | None = None
        self._shortened_sessions: set[date] = set()
        # ---- Performance caches (populated lazily in load_data) ----
        # Per-session minute-bar slices keyed by date. Built once after load_data
        # so ~50k callers across a sweep don't each do a full DataFrame scan.
        self._session_bars_cache: dict[date, pd.DataFrame] = {}
        # Sorted daily dates + their positional index for O(log n) lookups.
        self._daily_dates: list[date] = []
        self._vix_dates: list[date] = []
        # Small dict caches for hot scalar lookups.
        self._today_open_cache: dict[date, float] = {}
        self._vix_close_cache: dict[date, float] = {}
        self._previous_close_cache: dict[date, float] = {}
        self._trading_sessions_all: list[date] | None = None

    def load_data(self) -> None:
        data_cfg = self.config.get("data", {})
        minute_path = _resolve_path(data_cfg.get("minute_bar_path"))
        daily_path = _resolve_path(data_cfg.get("daily_bar_path"))
        vix_path = _resolve_path(data_cfg.get("vix_daily_path"))

        minute_bars = pd.read_parquet(minute_path).copy()
        daily_bars = pd.read_parquet(daily_path).copy()
        vix_daily = pd.read_parquet(vix_path).copy()

        minute_bars = self._normalise_minute_bars(minute_bars)
        daily_bars = self._normalise_daily_bars(daily_bars)
        vix_daily = self._normalise_vix_daily(vix_daily)

        self._validate_minute_bars(minute_bars)
        self._validate_price_columns(daily_bars, ["open", "high", "low", "close"], "daily")
        self._validate_price_columns(vix_daily, ["open", "high", "low", "close"], "vix_daily")

        self._frames = _DataFrames(
            minute=minute_bars.sort_values("timestamp_utc").reset_index(drop=True),
            daily=daily_bars.sort_values("date").reset_index(drop=True),
            vix_daily=vix_daily.sort_values("date").reset_index(drop=True),
        )
        self._detect_shortened_sessions()
        self._build_caches()

    def _build_caches(self) -> None:
        """Precompute per-session slices and sorted date arrays.

        Called once at end of load_data. Makes subsequent get_session_bars /
        get_daily_bars_before / get_vix_for_date calls O(1) or O(log n) instead
        of O(rows) full DataFrame scans.
        """
        assert self._frames is not None
        minute = self._frames.minute
        # Build per-session DataFrames in a single groupby pass. Parent is already
        # sorted by timestamp_utc so sort=False preserves chronological order.
        session_dates_arr = minute["timestamp_et"].dt.date.to_numpy()
        for sess_date, group in minute.groupby(session_dates_arr, sort=False):
            self._session_bars_cache[sess_date] = group.reset_index(drop=True)
        self._trading_sessions_all = sorted(self._session_bars_cache.keys())
        self._daily_dates = list(self._frames.daily["date"].tolist())
        self._vix_dates = list(self._frames.vix_daily["date"].tolist())

    def get_minute_bars(self, start_dt: Any, end_dt: Any) -> pd.DataFrame:
        minute = self._minute_df()
        start_ts = pd.Timestamp(start_dt)
        end_ts = pd.Timestamp(end_dt)
        start_utc = start_ts.tz_localize("UTC") if start_ts.tzinfo is None else start_ts.tz_convert("UTC")
        end_utc = end_ts.tz_localize("UTC") if end_ts.tzinfo is None else end_ts.tz_convert("UTC")
        mask = (minute["timestamp_utc"] >= start_utc) & (minute["timestamp_utc"] <= end_utc)
        return minute.loc[mask].copy().reset_index(drop=True)

    def get_daily_bars_before(self, as_of_date: Any, lookback_days: int) -> pd.DataFrame:
        if lookback_days <= 0:
            raise ValueError("lookback_days must be positive")
        daily = self._daily_df()
        as_of = _as_date(as_of_date)
        if not self._daily_dates:
            # Fallback (provider used without load_data / caches not built).
            rows = daily.loc[daily["date"] < as_of]
            return rows.tail(lookback_days).copy().reset_index(drop=True)
        import bisect
        end_idx = bisect.bisect_left(self._daily_dates, as_of)
        start_idx = max(0, end_idx - lookback_days)
        if start_idx >= end_idx:
            return daily.iloc[0:0].copy().reset_index(drop=True)
        return daily.iloc[start_idx:end_idx].copy().reset_index(drop=True)

    def get_session_bars(self, session_date: Any) -> pd.DataFrame:
        session = _as_date(session_date)
        cached = self._session_bars_cache.get(session)
        if cached is not None:
            return cached.copy()
        # Fallback for tests that construct provider state without load_data.
        minute = self._minute_df()
        return minute.loc[minute["timestamp_et"].dt.date == session].copy().reset_index(drop=True)

    def get_today_open(self, session_date: Any) -> float:
        session = _as_date(session_date)
        cached = self._today_open_cache.get(session)
        if cached is not None:
            return cached
        session_bars = self.get_session_bars(session)
        if session_bars.empty:
            raise ValueError(f"No minute bars found for session {session_date}")
        value = float(session_bars["open"].iloc[0])
        self._today_open_cache[session] = value
        return value

    def get_previous_close(self, session_date: Any) -> float:
        session = _as_date(session_date)
        cached = self._previous_close_cache.get(session)
        if cached is not None:
            return cached
        daily = self._daily_df()
        if not self._daily_dates:
            prior = daily.loc[daily["date"] < session]
            if prior.empty:
                raise ValueError(f"No daily bars before {session}")
            value = float(prior["close"].iloc[-1])
        else:
            import bisect
            idx = bisect.bisect_left(self._daily_dates, session)
            if idx == 0:
                raise ValueError(f"No daily bars before {session}")
            value = float(daily.iloc[idx - 1]["close"])
        self._previous_close_cache[session] = value
        return value

    def get_vix_for_date(self, session_date: Any) -> float:
        session = _as_date(session_date)
        cached = self._vix_close_cache.get(session)
        if cached is not None:
            return cached
        vix = self._vix_df()
        if not self._vix_dates:
            prior = vix.loc[vix["date"] <= session]
            if prior.empty:
                raise ValueError(f"No VIX bars on or before {session}")
            value = float(prior["close"].iloc[-1])
        else:
            import bisect
            # bisect_right gives insertion point after equal entries, so idx-1
            # is the largest date <= session (matches original `<= session`).
            idx = bisect.bisect_right(self._vix_dates, session)
            if idx == 0:
                raise ValueError(f"No VIX bars on or before {session}")
            value = float(vix.iloc[idx - 1]["close"])
        self._vix_close_cache[session] = value
        return value

    def get_vix_regime_for_date(self, session_date: Any) -> str:
        vix = self._vix_df()
        session = _as_date(session_date)
        prior = vix.loc[vix["date"] <= session]
        if prior.empty:
            return "UNKNOWN"
        if "vix_regime" in prior.columns and pd.notna(prior["vix_regime"].iloc[-1]):
            return str(prior["vix_regime"].iloc[-1])
        value = float(prior["close"].iloc[-1])
        if value < 20:
            return "NORMAL"
        if value < 40:
            return "ELEVATED"
        if value < 60:
            return "EXTREME"
        return "EMERGENCY"

    def get_trading_sessions(self, start_date: Any, end_date: Any) -> list[date]:
        start_day = _as_date(start_date)
        end_day = _as_date(end_date)
        all_sessions = self._trading_sessions_all
        if all_sessions is None:
            minute = self._minute_df()
            all_sessions = sorted(set(minute["timestamp_et"].dt.date))
            self._trading_sessions_all = all_sessions
        import bisect
        lo = bisect.bisect_left(all_sessions, start_day)
        hi = bisect.bisect_right(all_sessions, end_day)
        return all_sessions[lo:hi]

    @property
    def shortened_sessions(self) -> set[date]:
        return set(self._shortened_sessions)

    def _minute_df(self) -> pd.DataFrame:
        if self._frames is None:
            raise RuntimeError("load_data() must be called before reading bars")
        return self._frames.minute

    def _daily_df(self) -> pd.DataFrame:
        if self._frames is None:
            raise RuntimeError("load_data() must be called before reading bars")
        return self._frames.daily

    def _vix_df(self) -> pd.DataFrame:
        if self._frames is None:
            raise RuntimeError("load_data() must be called before reading bars")
        return self._frames.vix_daily

    @staticmethod
    def _normalise_minute_bars(df: pd.DataFrame) -> pd.DataFrame:
        if "timestamp_utc" not in df.columns:
            if "timestamp" in df.columns:
                df["timestamp_utc"] = pd.to_datetime(df["timestamp"], utc=True)
            else:
                raise ValueError("minute bars must include timestamp_utc or timestamp column")
        else:
            df["timestamp_utc"] = pd.to_datetime(df["timestamp_utc"], utc=True)
        if "timestamp_et" not in df.columns:
            df["timestamp_et"] = df["timestamp_utc"].dt.tz_convert(NY_TZ)
        else:
            df["timestamp_et"] = pd.to_datetime(df["timestamp_et"], utc=True).dt.tz_convert(NY_TZ)
        return df

    @staticmethod
    def _normalise_daily_bars(df: pd.DataFrame) -> pd.DataFrame:
        if "date" not in df.columns:
            if "timestamp" in df.columns:
                df["date"] = pd.to_datetime(df["timestamp"]).dt.date
            else:
                raise ValueError("daily bars must include date column")
        else:
            df["date"] = pd.to_datetime(df["date"]).dt.date
        return df

    @staticmethod
    def _normalise_vix_daily(df: pd.DataFrame) -> pd.DataFrame:
        if "date" not in df.columns:
            if "timestamp" in df.columns:
                df["date"] = pd.to_datetime(df["timestamp"]).dt.date
            else:
                raise ValueError("vix bars must include date column")
        else:
            df["date"] = pd.to_datetime(df["date"]).dt.date
        return df

    def _validate_minute_bars(self, minute: pd.DataFrame) -> None:
        self._validate_price_columns(minute, ["open", "high", "low", "close"], "minute")
        if minute["timestamp_utc"].duplicated().any():
            dupes = int(minute["timestamp_utc"].duplicated().sum())
            raise ValueError(f"Duplicate minute timestamps detected: {dupes}")
        zero_volume = minute["volume"].fillna(0) == 0
        if zero_volume.any():
            warnings.warn(
                f"Zero-volume minute bars detected: {int(zero_volume.sum())}",
                RuntimeWarning,
                stacklevel=2,
            )
        self._validate_regular_session(minute)
        self._warn_missing_intraday_bars(minute)

    @staticmethod
    def _validate_price_columns(df: pd.DataFrame, columns: list[str], label: str) -> None:
        for column in columns:
            if column not in df.columns:
                raise ValueError(f"{label} bars missing required column: {column}")
            non_positive = df[column].astype(float) <= 0
            if non_positive.any():
                raise ValueError(
                    f"{label} bars contain non-positive values in {column}: {int(non_positive.sum())} rows"
                )

    def _validate_regular_session(self, minute: pd.DataFrame) -> None:
        include_extended = bool(self.config.get("data", {}).get("include_extended_hours", False))
        if include_extended:
            return
        session_times = minute["timestamp_et"].dt.time
        in_session = (session_times >= REGULAR_OPEN) & (session_times < REGULAR_CLOSE)
        outside_rows = minute.loc[~in_session]
        if not outside_rows.empty:
            sample = outside_rows["timestamp_et"].iloc[0].isoformat()
            raise ValueError(f"Minute bars contain non-regular-session timestamps; first example: {sample}")

    def _warn_missing_intraday_bars(self, minute: pd.DataFrame) -> None:
        missing_sessions: list[date] = []
        for session_date, group in minute.groupby(minute["timestamp_et"].dt.date):
            full_index = pd.date_range(
                start=NY_TZ.localize(datetime.combine(session_date, REGULAR_OPEN)),
                end=NY_TZ.localize(datetime.combine(session_date, time(15, 59))),
                freq="1min",
                tz=NY_TZ,
            )
            existing = pd.DatetimeIndex(group["timestamp_et"].dt.floor("min"))
            if len(existing) < len(full_index):
                missing = len(full_index.difference(existing))
                if missing > 0:
                    missing_sessions.append(session_date)
                    warnings.warn(
                        f"Missing {missing} one-minute bars for session {session_date}",
                        RuntimeWarning,
                        stacklevel=2,
                    )
        if missing_sessions:
            LOGGER.info("Sessions with missing bars: %s", ", ".join(sorted(d.isoformat() for d in missing_sessions)))

    def _detect_shortened_sessions(self) -> None:
        minute = self._minute_df()
        self._shortened_sessions.clear()
        for session_date, group in minute.groupby(minute["timestamp_et"].dt.date):
            if len(group) < 390:
                self._shortened_sessions.add(session_date)
