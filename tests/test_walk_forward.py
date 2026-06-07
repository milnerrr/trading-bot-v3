"""Tests for WalkForwardEngine fold construction and optimization wiring."""

from __future__ import annotations

import pandas as pd

from src.backtest.walk_forward import WalkForwardEngine


class _DummyProvider:
    def get_trading_sessions(self, start_date, end_date):
        _ = (start_date, end_date)
        return []


def _base_strategy():
    return {
        "symbol": "SPY",
        "noise_boundary": {"lookback_days": 14, "legacy_gap_adjustment": False, "use_absolute_returns": True},
        "position_sizing": {"target_daily_vol_pct": 2.0, "max_leverage": 4.0, "max_position_pct_of_equity": 1.0},
        "risk_manager": {
            "max_daily_loss_pct": 2.0,
            "max_open_positions": 1,
            "max_vix_regime_entry": 80.0,
            "vix_elevated_threshold": 40.0,
            "vix_elevated_size_multiplier": 1.5,
            "emergency_stop_vix": 60.0,
        },
    }


def _backtest_config():
    return {
        "run": {
            "run_name": "test",
            "symbol": "SPY",
            "start_date": "2020-01-01",
            "end_date": "2020-12-31",
            "initial_equity": 10000.0,
        },
        "walk_forward": {
            "train_months": 3,
            "test_months": 1,
            "step_months": 1,
            "min_train_trades": 1,
            "purge_days_between_train_test": 1,
        },
        "parameter_grid": {"noise_boundary.lookback_days": [10, 14]},
        "execution_model": {"reject_if_no_next_bar": True},
        "risk_simulation": {"intraday_margin_multiplier": 4.0},
    }


def test_fold_builder_produces_rolling_windows_with_purge():
    engine = WalkForwardEngine(_DummyProvider(), _base_strategy(), _backtest_config())
    folds = engine.build_folds()
    assert len(folds) > 0
    assert folds[0].purge_start > folds[0].train_end
    assert folds[0].test_start > folds[0].purge_end


def test_optimise_on_train_calls_train_window_only(monkeypatch):
    engine = WalkForwardEngine(_DummyProvider(), _base_strategy(), _backtest_config())
    fold = engine.build_folds()[0]
    called_window_types = []

    def fake_run_window(**kwargs):
        called_window_types.append(kwargs["window_type"])
        return {
            "trades": pd.DataFrame([{"pnl_usd": 1.0, "side": "LONG", "holding_minutes": 1}]),
            "daily_equity": pd.DataFrame({"date": ["2020-01-01"], "end_equity": [10000.0]}),
            "fold_metrics": {
                "total_return": 1.0,
                "cagr": 1.0,
                "sharpe": 1.0,
                "sortino": 1.0,
                "max_drawdown": -1.0,
                "profit_factor": 1.5,
                "win_rate": 50.0,
                "total_trades": 10,
            },
            "event_log": [],
        }

    monkeypatch.setattr(engine, "_run_window", fake_run_window)
    engine.optimise_on_train(fold)
    assert called_window_types
    assert set(called_window_types) == {"train"}


def test_selected_params_are_frozen_for_test(monkeypatch):
    engine = WalkForwardEngine(_DummyProvider(), _base_strategy(), _backtest_config())
    fold = engine.build_folds()[0]
    observed_params = {}

    def fake_run_window(**kwargs):
        observed_params["params"] = kwargs["params"]
        return {
            "trades": pd.DataFrame(),
            "daily_equity": pd.DataFrame(),
            "fold_metrics": {
                "total_return": 0.0,
                "cagr": 0.0,
                "sharpe": 0.0,
                "sortino": 0.0,
                "max_drawdown": 0.0,
                "profit_factor": 0.0,
                "win_rate": 0.0,
                "total_trades": 0,
            },
            "event_log": [],
        }

    monkeypatch.setattr(engine, "_run_window", fake_run_window)
    selected = {"noise_boundary.lookback_days": 14, "_train_score": 1.0}
    engine.test_out_of_sample(fold, selected)
    assert observed_params["params"] == {"noise_boundary.lookback_days": 14}
