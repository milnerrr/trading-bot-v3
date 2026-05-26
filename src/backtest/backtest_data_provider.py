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
        rows = daily.loc[daily["date"] < as_of]
        return rows.tail(lookback_days).copy().reset_index(drop=True)

    def get_session_bars(self, session_date: Any) -> pd.DataFrame:
        minute = self._minute_df()
        session = _as_date(session_date)
        return minute.loc[minute["timestamp_et"].dt.date == session].copy().reset_index(drop=True)

    def get_today_open(self, session_date: Any) -> float:
        session_bars = self.get_session_bars(session_date)
        if session_bars.empty:
            raise ValueError(f"No minute bars found for session {session_date}")
        return float(session_bars["open"].iloc[0])

    def get_previous_close(self, session_date: Any) -> float:
        daily = self._daily_df()
        session = _as_date(session_date)
        prior = daily.loc[daily["date"] < session]
        if prior.empty:
            raise ValueError(f"No daily bars before {session}")
        return float(prior["close"].iloc[-1])

    def get_vix_for_date(self, session_date: Any) -> float:
        vix = self._vix_df()
        session = _as_date(session_date)
        prior = vix.loc[vix["date"] <= session]
        if prior.empty:
            raise ValueError(f"No VIX bars on or before {session}")
        return float(prior["close"].iloc[-1])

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
        minute = self._minute_df()
        start_day = _as_date(start_date)
        end_day = _as_date(end_date)
        session_dates = sorted(set(minute["timestamp_et"].dt.date))
        return [session for session in session_dates if start_day <= session <= end_day]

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
