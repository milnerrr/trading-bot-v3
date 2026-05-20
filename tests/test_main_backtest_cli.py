"""Tests for backtest CLI intraday tuning overrides."""

from __future__ import annotations

import argparse
from types import SimpleNamespace

import config
from main import apply_intraday_cli_overrides, parse_enabled_strategies_arg, refresh_intraday_config_aliases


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


def test_parse_enabled_strategies_arg_rejects_invalid_strategy():
    try:
        parse_enabled_strategies_arg("ema_momentum,invalid")
    except ValueError as exc:
        assert "invalid" in str(exc)
    else:
        raise AssertionError("expected ValueError for unsupported enabled strategy")


def test_refresh_intraday_config_aliases_updates_strategy_modules(monkeypatch):
    import core.intraday_orchestrator as intraday_orchestrator_mod
    import core.intraday_strategies.ema_momentum as ema_momentum_mod
    import core.intraday_strategies.vwap_mr as vwap_mr_mod

    sentinel = SimpleNamespace(
        enabled_strategies=("vwap_mr",),
        vwap_mr=SimpleNamespace(enabled=True),
        ema_momentum=SimpleNamespace(enabled=True),
    )
    monkeypatch.setattr(config, "INTRADAY", sentinel)

    refresh_intraday_config_aliases()

    assert intraday_orchestrator_mod.INTRADAY_CFG is sentinel
    assert vwap_mr_mod.INTRADAY_CFG is sentinel
    assert ema_momentum_mod.INTRADAY_CFG is sentinel
