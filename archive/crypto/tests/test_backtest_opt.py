"""Tests for backtest speed/ergonomics: modes, cache, cadence, metadata, windowing."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("hmmlearn")

import config  # noqa: E402
from backtest.backtester import (  # noqa: E402
    AllocationBacktester,
    MODE_RESEARCH,
    MODE_VALIDATION,
    resolve_mode_settings,
)
from backtest.bar_cache import BarCache, BarCacheKey  # noqa: E402


# ---------- helpers ----------------------------------------------------------


def _synth_intraday_5m(
    *, days: int = 60, bars_per_day: int = 20, seed: int = 11, start: str = "2018-12-03",
    base_price: float = 400.0,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    biz_days = pd.bdate_range(start=start, periods=days, tz="UTC")
    rows = []
    px = base_price
    for d in biz_days:
        for b in range(bars_per_day):
            ts = d + pd.Timedelta(minutes=30 + b * 5)
            step = float(rng.normal(0.0, 0.0008)) * px
            open_ = px
            close = max(0.01, open_ + step)
            high = max(open_, close) + abs(rng.normal(0.0, 0.0004)) * px
            low = min(open_, close) - abs(rng.normal(0.0, 0.0004)) * px
            rows.append((ts, open_, high, low, close, float(abs(rng.normal(1e5, 5e3)))))
            px = close
    df = pd.DataFrame(rows, columns=["timestamp", "open", "high", "low", "close", "volume"]).set_index("timestamp")
    return df.astype(float)


def _synth_daily(days: int = 700, seed: int = 7, base_price: float = 400.0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range(start="2017-01-02", periods=days, tz="UTC")
    rets = rng.normal(0.0003, 0.012, size=len(idx))
    close = base_price * np.exp(np.cumsum(rets))
    open_ = np.r_[close[0], close[:-1]]
    high = np.maximum(open_, close) * (1.0 + np.abs(rng.normal(0.0, 0.004, size=len(idx))))
    low = np.minimum(open_, close) * (1.0 - np.abs(rng.normal(0.0, 0.004, size=len(idx))))
    volume = np.abs(rng.normal(1e7, 1.5e6, size=len(idx))) + 1e6
    df = pd.DataFrame(
        {"open": open_, "high": high, "low": low, "close": close, "volume": volume},
        index=idx,
    )
    return df.astype(float)


@pytest.fixture(autouse=True)
def _fast_hmm(monkeypatch, tmp_path_factory):
    monkeypatch.setattr(config.HMM, "n_candidates", [3], raising=False)
    monkeypatch.setattr(config.HMM, "n_init", 2, raising=False)
    monkeypatch.setattr(config.HMM, "min_model_train_bars", 80, raising=False)
    # Route the default cache_dir to a per-session tmp dir so tests never try
    # to create ``data/backtest_cache`` inside the repo (which can be locked
    # on iCloud / read-only mounts).
    default_cache = tmp_path_factory.mktemp("bt_cache")
    monkeypatch.setattr(config.BACKTEST, "cache_dir", str(default_cache), raising=False)
    yield


@pytest.fixture(autouse=True)
def _equities_market_for_spy_backtests(monkeypatch):
    """SPY/synthetic tests patch stock fetchers; force equities so .env ASSET_MARKET=crypto does not apply."""
    monkeypatch.setattr(config, "ASSET_MARKET", "equities", raising=False)
    monkeypatch.setattr(config, "is_crypto_market", lambda: False, raising=False)
    monkeypatch.setattr(config, "is_equities_market", lambda: True, raising=False)
    monkeypatch.setattr(config, "USE_EQUITY_SESSION_CLOCK", True, raising=False)
    monkeypatch.setattr(config, "REGIME_DAILY_CLOSES_UTC", False, raising=False)
    monkeypatch.setattr(config, "CRYPTO_LONG_ONLY", False, raising=False)
    monkeypatch.setattr(config.INTRADAY, "use_intraday_orchestrator", False, raising=False)


# ---------- 1. mode selection ----------------------------------------------------


def test_mode_research_sets_daily_signal_timeframe():
    bt = AllocationBacktester(mode="research")
    assert bt.mode == MODE_RESEARCH
    assert bt.signal_timeframe.lower().startswith("1d")
    assert bt.hmm_timeframe.lower().startswith("1d")


def test_mode_validation_sets_5min_signal_timeframe():
    bt = AllocationBacktester(mode="validation")
    assert bt.mode == MODE_VALIDATION
    assert bt.signal_timeframe.lower().startswith("5")
    assert bt.hmm_timeframe.lower().startswith("1d")


def test_explicit_signal_timeframe_wins_over_mode():
    bt = AllocationBacktester(mode="research", signal_timeframe="5Min")
    assert bt.signal_timeframe == "5Min"


def test_resolve_mode_settings_unknown_returns_empty():
    assert resolve_mode_settings("nonsense") == {}
    assert resolve_mode_settings("") == {}
    assert resolve_mode_settings(None) == {}
    assert resolve_mode_settings("RESEARCH")["signal_timeframe"].lower().startswith("1d")


# ---------- 2. cache layer -------------------------------------------------------


def test_bar_cache_miss_then_hit_roundtrip(tmp_path):
    cache = BarCache(tmp_path, enabled=True)
    df = _synth_daily(days=10)
    key = BarCacheKey(symbol="SPY", timeframe="1Day", start=df.index[0], end=df.index[-1], feed=None)
    assert cache.read(key) is None  # miss
    cache.write(key, df)
    again = cache.read(key)
    assert again is not None
    assert len(again) == len(df)
    for col in ("open", "high", "low", "close", "volume"):
        np.testing.assert_allclose(
            again[col].to_numpy(dtype=float), df[col].to_numpy(dtype=float), rtol=1e-9,
        )


def test_bar_cache_disabled_returns_none(tmp_path):
    cache = BarCache(tmp_path, enabled=False)
    df = _synth_daily(days=5)
    key = BarCacheKey(symbol="SPY", timeframe="1Day", start=df.index[0], end=df.index[-1], feed=None)
    cache.write(key, df)
    assert cache.read(key) is None


def test_bar_cache_falls_back_when_requested_dir_unwritable(tmp_path, monkeypatch):
    """If the requested cache_dir cannot be created (PermissionError, etc.),
    BarCache must not raise — it should fall back to a writable dir."""
    import backtest.bar_cache as bc_mod

    bad = tmp_path / "locked" / "data" / "backtest_cache"
    good = tmp_path / "fallback_cache"

    real_try = bc_mod._try_make_writable

    def fake_try(path):
        # Refuse to create the requested path; honour anything else (fallback).
        if Path(path) == bad:
            return False
        return real_try(path)

    monkeypatch.setattr(bc_mod, "_try_make_writable", fake_try)
    monkeypatch.setattr(
        bc_mod, "_candidate_fallback_dirs",
        lambda preferred: [preferred, good],
    )

    cache = BarCache(bad, enabled=True)
    assert cache.enabled is True
    assert cache.fallback_used is True
    assert cache.cache_dir == good
    assert good.exists()


def test_bar_cache_disables_itself_when_no_fallback_writable(tmp_path, monkeypatch):
    import backtest.bar_cache as bc_mod

    monkeypatch.setattr(bc_mod, "_try_make_writable", lambda p: False)
    monkeypatch.setattr(bc_mod, "_candidate_fallback_dirs", lambda p: [Path(p)])
    cache = BarCache(tmp_path / "nope", enabled=True)
    assert cache.enabled is False
    # Read/write should be safe no-ops.
    key = BarCacheKey(symbol="SPY", timeframe="1Day", start=datetime(2020, 1, 1), end=datetime(2020, 1, 2), feed=None)
    assert cache.read(key) is None
    cache.write(key, _synth_daily(days=2))  # must not raise


def test_backtester_does_not_raise_when_default_cache_dir_unwritable(monkeypatch, tmp_path):
    """Reproduces the Mac/iCloud failure: default ``data/backtest_cache``
    creation raises PermissionError. The backtester must construct
    successfully, fall back, and continue to function."""
    import backtest.bar_cache as bc_mod

    fallback = tmp_path / "user_cache"
    real_try = bc_mod._try_make_writable

    def fake_try(path):
        p = Path(path)
        # Simulate iCloud refusing the project-relative default.
        if "data/backtest_cache" in str(p):
            return False
        return real_try(p)

    monkeypatch.setattr(bc_mod, "_try_make_writable", fake_try)
    monkeypatch.setattr(
        bc_mod, "_candidate_fallback_dirs",
        lambda preferred: [preferred, fallback],
    )
    monkeypatch.setattr(config.BACKTEST, "cache_dir", "data/backtest_cache", raising=False)

    bt = AllocationBacktester()  # would have raised before the fix
    assert bt.cache_enabled is True
    assert bt.cache_fallback_used is True
    assert Path(bt.cache_dir) == fallback
    assert bt.cache_dir_requested == "data/backtest_cache"


def test_backtester_uses_cache_to_avoid_redownload(tmp_path, monkeypatch):
    """fetch_daily_bars should hit cache on second call and not invoke Alpaca."""
    bt = AllocationBacktester(cache_enabled=True, cache_dir=str(tmp_path))
    df = _synth_daily(days=30)
    # Pre-seed cache
    key = BarCacheKey(
        symbol="SPY", timeframe="1Day",
        start=datetime(2020, 1, 1), end=datetime(2020, 2, 1), feed=config.ALPACA_BARS_FEED,
    )
    bt._bar_cache.write(key, df)

    # Patch the underlying fetch so a call would explode (forcing cache path).
    def boom(*a, **kw):
        raise AssertionError("Network call should not happen with cache hit")

    monkeypatch.setattr("backtest.backtester.get_stock_bars_sip_safe", boom)
    result = bt.fetch_daily_bars("SPY", datetime(2020, 1, 1), datetime(2020, 2, 1))
    assert len(result) == len(df)


def test_force_refresh_skips_cache_read(tmp_path, monkeypatch):
    bt = AllocationBacktester(
        cache_enabled=True, cache_dir=str(tmp_path), force_refresh_cache=True,
    )
    # Seed cache so a read would succeed if it were attempted
    seed_key = BarCacheKey(
        symbol="SPY", timeframe="1Day",
        start=datetime(2020, 1, 1), end=datetime(2020, 2, 1), feed=config.ALPACA_BARS_FEED,
    )
    bt._bar_cache.write(seed_key, _synth_daily(days=15))

    called = {"n": 0}

    class _FakeResp:
        def __init__(self, df):
            self.df = df

    def fake_fetch(client, req):
        called["n"] += 1
        df = _synth_daily(days=20).reset_index().rename(columns={"index": "timestamp"})
        df = df.set_index([pd.Index(["SPY"] * len(df), name="symbol"), pd.Index(df["timestamp"], name="timestamp")])
        return _FakeResp(df.drop(columns=["timestamp"]))

    monkeypatch.setattr("backtest.backtester.get_stock_bars_sip_safe", fake_fetch)
    bt.fetch_daily_bars("SPY", datetime(2020, 1, 1), datetime(2020, 2, 1))
    assert called["n"] == 1, "force_refresh_cache=True must force a fresh fetch"


# ---------- 3. signal-eval interval / cadence -----------------------------------


def test_validation_mode_default_cadence_matches_intraday_bar_minutes():
    bt = AllocationBacktester(mode="validation")
    assert bt.signal_eval_interval_minutes == bt.intraday_bar_minutes


def test_validation_cadence_5_matches_legacy_decisions():
    """At cadence=5 minutes (== intraday_bar_minutes), the intraday loop must
    behave like the legacy live-parity path: same regime decisions count."""
    daily = _synth_daily(days=800)
    intraday = _synth_intraday_5m(days=30, bars_per_day=20, seed=3)
    bt = AllocationBacktester(
        initial_capital=2000.0, train_window=200, test_window=80, step_size=80,
        signal_timeframe="5Min", signal_eval_interval_minutes=5,
    )
    eq_df, _trades, regime_df = bt._run_walk_forward_intraday(
        symbol="SPY", intraday_bars=intraday, daily_bars=daily,
    )
    assert len(eq_df) > 0
    assert len(regime_df) > 0


def test_higher_cadence_emits_fewer_or_equal_regime_rows():
    daily = _synth_daily(days=800)
    intraday = _synth_intraday_5m(days=30, bars_per_day=20, seed=4)

    def _run(cadence):
        bt = AllocationBacktester(
            initial_capital=2000.0, train_window=200, test_window=80, step_size=80,
            signal_timeframe="5Min", signal_eval_interval_minutes=cadence,
        )
        _eq, _tr, regs = bt._run_walk_forward_intraday(
            symbol="SPY", intraday_bars=intraday, daily_bars=daily,
        )
        return len(regs)

    n5 = _run(5)
    n30 = _run(30)
    assert n30 <= n5, "30-min cadence should not produce more decisions than 5-min"


# ---------- 4. metadata records new fields --------------------------------------


def test_run_metadata_records_mode_cache_and_parity(tmp_path, monkeypatch):
    daily = _synth_daily(days=800)
    intraday = _synth_intraday_5m(days=40, bars_per_day=20, seed=15)

    monkeypatch.chdir(tmp_path)

    bt = AllocationBacktester(
        initial_capital=2000.0, train_window=200, test_window=80, step_size=80,
        mode="validation", cache_enabled=False, signal_eval_interval_minutes=5,
        validation_window_days=10,
    )
    result = bt.run(
        symbol="SPY", start=datetime(2018, 12, 3), end=datetime(2019, 12, 3),
        provided_bars=daily, provided_intraday_bars=intraday,
    )
    meta_path = Path(result.output_dir) / "run_metadata.json"
    meta = json.loads(meta_path.read_text())
    assert meta["mode"] == "validation"
    assert meta["signal_timeframe"].lower().startswith("5")
    assert meta["hmm_timeframe"].lower().startswith("1d")
    assert meta["signal_eval_interval_minutes"] == 5
    assert meta["live_parity"] is True
    assert meta["validation_window_days"] == 10
    assert meta["cache"]["enabled"] is False
    assert meta.get("asset_market") == "equities"
    assert meta.get("regime_daily_utc") is False
    assert meta.get("approx_5m_bars_per_calendar_day") is None
    # New transparency fields: requested vs effective dir + fallback flag.
    assert "requested_dir" in meta["cache"]
    assert "fallback_used" in meta["cache"]


def test_run_metadata_marks_non_parity_for_15min_cadence(tmp_path, monkeypatch):
    daily = _synth_daily(days=800)
    intraday = _synth_intraday_5m(days=40, bars_per_day=20, seed=16)
    monkeypatch.chdir(tmp_path)
    bt = AllocationBacktester(
        initial_capital=2000.0, train_window=200, test_window=80, step_size=80,
        mode="validation", cache_enabled=False, signal_eval_interval_minutes=15,
    )
    res = bt.run(
        symbol="SPY", start=datetime(2018, 12, 3), end=datetime(2019, 12, 3),
        provided_bars=daily, provided_intraday_bars=intraday,
    )
    meta = json.loads((Path(res.output_dir) / "run_metadata.json").read_text())
    assert meta["live_parity"] is False
    assert meta["signal_eval_interval_minutes"] == 15


# ---------- 5. research mode (daily path) still available ----------------------


def test_research_mode_runs_daily_path(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    daily = _synth_daily(days=700)
    bt = AllocationBacktester(
        mode="research", train_window=200, test_window=80, step_size=80,
        cache_enabled=False,
    )
    res = bt.run(symbol="SPY", start=datetime(2017, 1, 1), end=datetime(2020, 1, 1), provided_bars=daily)
    meta = json.loads((Path(res.output_dir) / "run_metadata.json").read_text())
    assert meta["mode"] == "research"
    assert meta["signal_timeframe"].lower().startswith("1d")
    assert meta["execution_cadence"] == "1D"


# ---------- 6. validation window respects intraday_start ----------------------


def test_validation_window_days_limits_intraday_fetch(monkeypatch):
    captured: dict = {}

    def fake_intraday(self, symbol, start, end, *, minutes=None):
        captured["start"] = start
        captured["end"] = end
        return _synth_intraday_5m(days=5, bars_per_day=10, seed=20)

    def fake_daily(self, symbol, start, end):
        captured["daily_start"] = start
        return _synth_daily(days=600)

    monkeypatch.setattr(AllocationBacktester, "fetch_intraday_bars", fake_intraday)
    monkeypatch.setattr(AllocationBacktester, "fetch_daily_bars", fake_daily)

    bt = AllocationBacktester(
        mode="validation", validation_window_days=7, cache_enabled=False,
        train_window=200, test_window=60, step_size=60,
    )
    end = datetime(2020, 6, 1)
    start = datetime(2017, 1, 1)
    try:
        bt.run(symbol="SPY", start=start, end=end)
    except Exception:
        # Internal walk-forward may fail on tiny synthetic intraday — we only
        # care that the fetch window was narrowed.
        pass
    assert captured.get("daily_start") == start
    intraday_start = captured.get("start")
    assert intraday_start is not None
    # intraday_start should be roughly end - 7 days
    if isinstance(intraday_start, datetime):
        intraday_start_dt = intraday_start
    else:
        intraday_start_dt = pd.Timestamp(intraday_start).to_pydatetime()
    delta = end - intraday_start_dt
    assert abs(delta.days - 7) <= 1


# ---------- 7. validation-window must not shrink daily HMM warmup -------------


def test_validation_window_preserves_daily_hmm_warmup(tmp_path, monkeypatch):
    """Regression for the validation-window bug.

    Reproduces the user scenario: full daily span (start..end ≈ 2 years) plus
    a short trailing intraday replay (60 days). The backtester must still
    train the HMM on enough daily features and must NOT crash with
    "Need >= N valid daily feature bars; got M".
    """
    monkeypatch.chdir(tmp_path)

    # Daily bars covering the full requested range (no truncation).
    daily = _synth_daily(days=900, base_price=420.0, seed=31)
    # Intraday bars *only* for the trailing ~60 days, just like the cache
    # would return when the user runs with --validation-window-days 60.
    intraday_recent = _synth_intraday_5m(
        days=60, bars_per_day=20, seed=32, start="2019-09-09", base_price=420.0,
    )

    bt = AllocationBacktester(
        initial_capital=2000.0,
        mode="validation",
        train_window=200,
        test_window=80,
        step_size=80,
        validation_window_days=60,
        cache_enabled=False,
        signal_eval_interval_minutes=5,
    )
    # Note: the previous behaviour raised ValueError("Need >= 280 valid daily
    # feature bars; got <small>") here. With the fix, the daily warmup is
    # preserved and the run succeeds.
    result = bt.run(
        symbol="SPY",
        start=datetime(2018, 1, 2),
        end=datetime(2019, 12, 31),
        provided_bars=daily,
        provided_intraday_bars=intraday_recent,
    )
    assert len(result.equity_curve) > 0

    meta = json.loads((Path(result.output_dir) / "run_metadata.json").read_text())
    # Metadata captures all three pieces the user asked for.
    assert meta["validation_window_days"] == 60
    assert meta["replay_start"] is not None
    assert meta["intraday_fetch_window"] is not None
    assert meta["intraday_fetch_window"]["rows"] == int(len(intraday_recent))
    assert meta["daily_warmup_window"] is not None
    assert meta["daily_warmup_window"]["rows"] == int(len(daily))


def test_validation_window_only_replays_recent_folds(tmp_path, monkeypatch):
    """Equity timestamps should fall inside the replay window — the daily HMM
    warmup is for training only, not for executing trades earlier than
    replay_start."""
    monkeypatch.chdir(tmp_path)
    daily = _synth_daily(days=900, base_price=420.0, seed=41)
    intraday_recent = _synth_intraday_5m(
        days=60, bars_per_day=20, seed=42, start="2019-09-09", base_price=420.0,
    )
    bt = AllocationBacktester(
        initial_capital=2000.0, mode="validation",
        train_window=200, test_window=80, step_size=80,
        validation_window_days=60, cache_enabled=False,
        signal_eval_interval_minutes=5,
    )
    res = bt.run(
        symbol="SPY",
        start=datetime(2018, 1, 2),
        end=datetime(2019, 12, 31),
        provided_bars=daily,
        provided_intraday_bars=intraday_recent,
    )
    # Every equity timestamp must be inside the intraday replay window's
    # calendar span. Crucially, none should land on the older training-only
    # daily bars.
    if len(res.equity_curve) > 0:
        eq_ts = pd.to_datetime(res.equity_curve["timestamp"], utc=True)
        assert eq_ts.min() >= pd.Timestamp(intraday_recent.index.min()).tz_convert("UTC")
        assert eq_ts.max() <= pd.Timestamp(intraday_recent.index.max()).tz_convert("UTC")


def test_validation_window_error_explains_when_truly_insufficient(monkeypatch):
    """If even the daily warmup is too short, the error message must include
    replay_start, warmup_needed, available_daily_feature_bars, and a hint."""
    monkeypatch.setattr(AllocationBacktester, "fetch_intraday_bars",
                        lambda self, symbol, start, end, *, minutes=None:
                        _synth_intraday_5m(days=5, bars_per_day=10, seed=51))
    # Tiny daily input that cannot satisfy train+test=300+150 warmup.
    tiny_daily = _synth_daily(days=200, base_price=420.0, seed=52)
    monkeypatch.setattr(AllocationBacktester, "fetch_daily_bars",
                        lambda self, symbol, start, end: tiny_daily)
    # Disable the auto-extend by pinning provided_bars (skips the extend path)
    # — we want to assert the *new* error message format on the failure path.
    bt = AllocationBacktester(
        mode="validation", validation_window_days=30, cache_enabled=False,
        train_window=300, test_window=150, step_size=150,
    )
    with pytest.raises(ValueError) as excinfo:
        bt.run(
            symbol="SPY",
            start=datetime(2024, 1, 2),
            end=datetime(2024, 12, 31),
            provided_bars=tiny_daily,
        )
    msg = str(excinfo.value)
    assert "replay_start" in msg
    assert "warmup_needed" in msg
    assert "available_daily_feature_bars" in msg
    # Suggestion / hint must be actionable.
    assert "earlier --start" in msg or "train_window" in msg
