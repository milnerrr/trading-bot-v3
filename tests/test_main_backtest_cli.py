"""Tests for backtest CLI intraday tuning overrides."""

from __future__ import annotations

import argparse
import copy
from types import SimpleNamespace

import config
import pytest
from main import (
    apply_intraday_cli_overrides,
    parse_bool_cli_arg,
    parse_enabled_strategies_arg,
    refresh_intraday_config_aliases,
)


@pytest.fixture(autouse=True)
def _restore_intraday_config():
    original = copy.deepcopy(config.INTRADAY)
    yield
    config.INTRADAY = original
    refresh_intraday_config_aliases()


def _args(**overrides) -> argparse.Namespace:
    base = {
        "vwap_zscore_entry": None,
        "vwap_adx_max": None,
        "vwap_atr_stop_multiple": None,
        "vwap_atr_pause_multiple": None,
        "vwap_tp_mode": None,
        "vwap_fixed_tp_atr_multiple": None,
        "vwap_cooldown_bars": None,
        "ema_adx_min": None,
        "ema_volume_multiple": None,
        "ema_atr_stop_multiple": None,
        "ema_atr_tp_multiple": None,
        "ema_cooldown_bars": None,
        "ema_allow_bear_bounce": None,
        "bb_period": None,
        "bb_stddev": None,
        "kc_period": None,
        "kc_atr_multiple": None,
        "bb_rsi_min": None,
        "bb_volume_multiple": None,
        "bb_min_atr_pct": None,
        "bb_atr_stop_multiple": None,
        "bb_atr_tp_multiple": None,
        "bb_cooldown_bars": None,
        "bb_max_hold_bars": None,
        "bb_require_close_above_prior_high": False,
        "bb_require_middle_slope_positive": False,
        "bb_require_price_above_vwap": False,
        "bb_enable_trailing_atr": False,
        "bb_trailing_atr_multiple": None,
        "bb_trail_after_atr_multiple": None,
        "donchian_lookback_bars": None,
        "donchian_use_close_channel": None,
        "donchian_volume_multiple": None,
        "donchian_atr_expansion_min": None,
        "donchian_atr_expansion_max": None,
        "donchian_confirmation_mode": None,
        "donchian_stop_mode": None,
        "donchian_atr_stop_multiple": None,
        "donchian_exit_mode": None,
        "donchian_atr_tp_multiple": None,
        "donchian_enable_trailing_atr": None,
        "donchian_trailing_atr_multiple": None,
        "donchian_max_hold_bars": None,
        "donchian_cooldown_bars": None,
        "enabled_strategies": None,
    }
    base.update(overrides)
    return argparse.Namespace(**base)


def test_apply_intraday_cli_overrides_updates_strategy_config():
    args = _args(
        vwap_zscore_entry=-2.5,
        vwap_adx_max=18.0,
        vwap_tp_mode="fixed_atr",
        vwap_fixed_tp_atr_multiple=1.25,
        ema_adx_min=20.0,
        ema_volume_multiple=1.25,
        ema_atr_stop_multiple=1.25,
        ema_atr_tp_multiple=1.5,
        enabled_strategies="ema_momentum",
    )
    apply_intraday_cli_overrides(args)
    assert config.INTRADAY.vwap_mr.zscore_entry == -2.5
    assert config.INTRADAY.vwap_mr.adx_max == 18.0
    assert config.INTRADAY.vwap_mr.tp_mode == "fixed_atr"
    assert config.INTRADAY.vwap_mr.fixed_tp_atr_multiple == 1.25
    assert config.INTRADAY.ema_momentum.adx_min == 20.0
    assert config.INTRADAY.ema_momentum.volume_multiple == 1.25
    assert config.INTRADAY.ema_momentum.atr_stop_multiple == 1.25
    assert config.INTRADAY.ema_momentum.atr_tp_multiple == 1.5
    assert config.INTRADAY.enabled_strategies == ("ema_momentum",)


def test_apply_intraday_cli_overrides_ema_allow_bear_bounce():
    args = _args(ema_allow_bear_bounce="false")
    apply_intraday_cli_overrides(args)
    assert config.INTRADAY.ema_momentum.allow_bear_bounce is False
    args2 = _args(ema_allow_bear_bounce="true")
    apply_intraday_cli_overrides(args2)
    assert config.INTRADAY.ema_momentum.allow_bear_bounce is True


def test_apply_intraday_cli_overrides_updates_bb_config():
    args = _args(
        bb_atr_tp_multiple=2.5,
        bb_volume_multiple=1.5,
        bb_rsi_min=55.0,
        bb_enable_trailing_atr=True,
        bb_max_hold_bars=24,
        bb_trailing_atr_multiple=1.25,
        bb_trail_after_atr_multiple=0.75,
        enabled_strategies="bb_squeeze",
    )
    apply_intraday_cli_overrides(args)

    assert config.INTRADAY.bb_keltner_squeeze.atr_tp_multiple == 2.5
    assert config.INTRADAY.bb_keltner_squeeze.volume_multiple == 1.5
    assert config.INTRADAY.bb_keltner_squeeze.rsi_min == 55.0
    assert config.INTRADAY.bb_keltner_squeeze.enable_trailing_atr is True
    assert config.INTRADAY.bb_keltner_squeeze.max_hold_bars == 24
    assert config.INTRADAY.bb_keltner_squeeze.trailing_atr_multiple == 1.25
    assert config.INTRADAY.bb_keltner_squeeze.trail_after_atr_multiple == 0.75
    assert config.INTRADAY.enabled_strategies == ("bb_squeeze",)


def test_apply_intraday_cli_overrides_updates_donchian_config():
    args = _args(
        donchian_lookback_bars=72,
        donchian_use_close_channel="false",
        donchian_volume_multiple=1.25,
        donchian_atr_expansion_min=1.1,
        donchian_atr_expansion_max=2.5,
        donchian_confirmation_mode="next_bar_hold",
        donchian_stop_mode="breakout_level_stop",
        donchian_atr_stop_multiple=1.75,
        donchian_exit_mode="trailing_atr",
        donchian_atr_tp_multiple=3.0,
        donchian_enable_trailing_atr="true",
        donchian_trailing_atr_multiple=1.25,
        donchian_max_hold_bars=48,
        donchian_cooldown_bars=9,
        enabled_strategies="donchian_breakout",
    )

    apply_intraday_cli_overrides(args)

    cfg = config.INTRADAY.donchian_breakout
    assert cfg.lookback_bars == 72
    assert cfg.use_close_channel is False
    assert cfg.volume_multiple == pytest.approx(1.25)
    assert cfg.atr_expansion_min == pytest.approx(1.1)
    assert cfg.atr_expansion_max == pytest.approx(2.5)
    assert cfg.confirmation_mode == "next_bar_hold"
    assert cfg.stop_mode == "breakout_level_stop"
    assert cfg.atr_stop_multiple == pytest.approx(1.75)
    assert cfg.exit_mode == "trailing_atr"
    assert cfg.atr_tp_multiple == pytest.approx(3.0)
    assert cfg.enable_trailing_atr is True
    assert cfg.trailing_atr_multiple == pytest.approx(1.25)
    assert cfg.max_hold_bars == 48
    assert cfg.cooldown_bars_after_stop == 9
    assert config.INTRADAY.enabled_strategies == ("donchian_breakout",)


def test_parse_enabled_strategies_arg_rejects_invalid_strategy():
    try:
        parse_enabled_strategies_arg("ema_momentum,invalid")
    except ValueError as exc:
        assert "invalid" in str(exc)
    else:
        raise AssertionError("expected ValueError for unsupported enabled strategy")


def test_parse_enabled_strategies_arg_accepts_bb_squeeze():
    assert parse_enabled_strategies_arg("ema_momentum,bb_squeeze") == ["ema_momentum", "bb_squeeze"]


def test_parse_enabled_strategies_arg_accepts_donchian_breakout():
    assert parse_enabled_strategies_arg("donchian_breakout") == ["donchian_breakout"]


def test_parse_bool_cli_arg_accepts_bare_and_explicit_values():
    assert parse_bool_cli_arg(True) is True
    assert parse_bool_cli_arg("true") is True
    assert parse_bool_cli_arg("false") is False


def test_refresh_intraday_config_aliases_updates_strategy_modules(monkeypatch):
    import core.intraday_orchestrator as intraday_orchestrator_mod
    import core.intraday_strategies.bb_squeeze as bb_squeeze_mod
    import core.intraday_strategies.donchian_breakout as donchian_breakout_mod
    import core.intraday_strategies.ema_momentum as ema_momentum_mod
    import core.intraday_strategies.vwap_mr as vwap_mr_mod

    sentinel = SimpleNamespace(
        enabled_strategies=("vwap_mr",),
        vwap_mr=SimpleNamespace(enabled=True),
        ema_momentum=SimpleNamespace(enabled=True),
        bb_keltner_squeeze=SimpleNamespace(enabled=True),
        donchian_breakout=SimpleNamespace(enabled=True),
    )
    monkeypatch.setattr(config, "INTRADAY", sentinel)

    refresh_intraday_config_aliases()

    assert intraday_orchestrator_mod.INTRADAY_CFG is sentinel
    assert bb_squeeze_mod.INTRADAY_CFG is sentinel
    assert donchian_breakout_mod.INTRADAY_CFG is sentinel
    assert vwap_mr_mod.INTRADAY_CFG is sentinel
    assert ema_momentum_mod.INTRADAY_CFG is sentinel
