"""Tests for config.py — regime scaffold sections and env-backed Alpaca settings."""

import config


def test_mode_is_paper_or_live():
    assert config.MODE in ("paper", "live")


def test_broker_symbols_non_empty():
    assert len(config.BROKER.symbols) > 0
    assert all(isinstance(s, str) for s in config.BROKER.symbols)


def test_watchlist_matches_broker():
    assert config.WATCHLIST == config.BROKER.symbols


def test_broker_timeframe():
    assert config.BROKER.timeframe == "1Day"


def test_capital_positive():
    assert config.CAPITAL_USD > 0
    assert config.BACKTEST.initial_capital > 0


def test_hmm_n_candidates():
    assert len(config.HMM.n_candidates) >= 1
    assert all(isinstance(n, int) for n in config.HMM.n_candidates)


def test_hmm_min_training_window():
    """~2 years daily for HMM fitting."""
    assert config.HMM.min_model_train_bars >= 504


def test_hmm_training_symbol():
    assert isinstance(config.HMM.training_symbol, str)
    assert len(config.HMM.training_symbol) >= 1


def test_hmm_training_timeframe():
    assert str(config.HMM.training_timeframe).lower().endswith("day")


def test_hmm_zscore_window():
    assert config.HMM.feature_zscore_window >= 50


def test_strategy_allocations_in_unit_interval():
    s = config.STRATEGY
    alloc = s.allocation
    for name in (
        "low_vol_allocation",
        "mid_vol_allocation_trend",
        "mid_vol_allocation_no_trend",
        "high_vol_allocation",
        "crash_allocation",
    ):
        v = getattr(alloc, name)
        assert 0 < v <= 1.0
    u = float(s.orchestrator_uncertainty.uncertainty_size_mult)
    assert 0 < u <= 1.0
    assert s.leverage.low_vol_leverage >= 1.0
    assert 0 < s.rebalance.rebalance_threshold <= 1.0


def test_risk_bounds():
    r = config.RISK
    assert 0 < r.max_risk_per_trade <= 1.0
    assert 0 < r.max_exposure <= 1.0
    assert r.max_leverage >= 1.0
    assert 0 < r.max_single_position <= 1.0
    assert r.max_concurrent >= 1
    assert r.max_daily_trades >= 1
    assert 0 < r.daily_dd_reduce <= r.daily_dd_halt <= 1.0
    assert 0 < r.weekly_dd_reduce <= r.weekly_dd_halt <= 1.0
    assert 0 < r.max_dd_from_peak <= 1.0
    assert r.consecutive_loss_limit >= 1


def test_backtest_windows():
    b = config.BACKTEST
    assert b.slippage_pct >= 0
    assert b.train_window >= 1
    assert b.test_window >= 1
    assert b.step_size >= 1
    assert b.risk_free_rate >= 0


def test_monitoring_positive():
    m = config.MONITORING
    assert m.dashboard_refresh_seconds >= 1
    assert m.alert_rate_limit_minutes >= 1
    assert m.regime_eval_interval_minutes >= 1


def test_eod_buffer():
    assert config.EOD_CLOSE_BUFFER_MIN > 0


def test_execution_atr_positive():
    assert config.EXECUTION.default_stop_atr_mult > 0
    assert config.EXECUTION.default_take_profit_atr_mult > 0


def test_normalize_asset_market_token():
    assert config._normalize_asset_market_token("equities") == "equities"
    assert config._normalize_asset_market_token("crypto") == "crypto"
    assert config._normalize_asset_market_token("BTC") == "crypto"
    assert config._normalize_asset_market_token(None) == "equities"


def test_crypto_preset_widens_shock_when_crypto(monkeypatch):
    monkeypatch.setenv("ASSET_MARKET", "crypto")
    import importlib

    importlib.reload(config)
    try:
        assert config.is_crypto_market()
        assert config.BROKER.symbols[0] == "BTC/USD"
        assert config.HMM.training_symbol == "BTC/USD"
        assert config.HMM.model_dir == "data/models/crypto"
        assert config.STRATEGY.shock.shock_return_threshold == -0.04
        assert config.USE_EQUITY_SESSION_CLOCK is False
        assert config.REGIME_DAILY_CLOSES_UTC is True
    finally:
        monkeypatch.delenv("ASSET_MARKET", raising=False)
        importlib.reload(config)
