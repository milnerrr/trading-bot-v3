"""Tests for the fast intraday sweep harness."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from backtest.fast_intraday_sweeper import (
    DonchianFastSweepHarness,
    classify_result,
    expand_grid,
    prepare_intraday_data,
    run_fast_sweep_cli,
    top_candidate_payload,
)
from core.intraday_strategies.metadata import build_intraday_metadata
from core.regime_strategies import Direction, Signal


def _bars(n: int = 90) -> pd.DataFrame:
    idx = pd.date_range("2026-01-01", periods=n, freq="5min", tz="UTC")
    close = 100.0 + np.linspace(0.0, 8.0, n)
    return pd.DataFrame(
        {
            "open": close - 0.1,
            "high": close + 0.5,
            "low": close - 0.5,
            "close": close,
            "volume": np.full(n, 10_000.0),
        },
        index=idx,
    )


def _fake_signal(ctx) -> Signal:
    px = float(ctx.bars_5m["close"].iloc[-1])
    diag = ctx.extra.get("strategy_diagnostics")
    if diag is not None:
        diag.inc("donchian_breakout", "bars_checked")
        diag.inc("donchian_breakout", "regime_pass")
        diag.inc("donchian_breakout", "breakout_pass")
        diag.inc("donchian_breakout", "trend_filter_pass")
        diag.inc("donchian_breakout", "atr_expansion_pass")
        diag.inc("donchian_breakout", "volume_pass")
        diag.inc("donchian_breakout", "confirmation_pass")
        diag.inc("donchian_breakout", "tp_distance_pass")
        diag.inc("donchian_breakout", "fee_edge_pass")
        diag.inc("donchian_breakout", "signal_emitted")
    return Signal(
        symbol=ctx.symbol,
        direction=Direction.LONG,
        confidence=0.9,
        entry_price=px,
        stop_loss=px - 2.0,
        take_profit=px + 10.0,
        position_size_pct=0.01,
        leverage=1.0,
        regime_id=-1,
        regime_name="disabled_fast_regime_only",
        regime_probability=1.0,
        timestamp=ctx.bar_timestamp.to_pydatetime(),
        reasoning="test signal",
        strategy_name="donchian_breakout",
        metadata=build_intraday_metadata(
            intraday_strategy_id="donchian_breakout",
            fast_regime=ctx.fast_regime,
            hmm_state="disabled_fast_regime_only",
            timeframe="5m",
            expected_edge_pct=0.10,
            estimated_round_trip_fee_pct=0.005,
            cooldown_bars_after_stop=2,
            max_hold_bars=5,
        ),
    )


def test_prepare_intraday_data_precomputes_regimes_and_indicators():
    bars = _bars()
    prepared = prepare_intraday_data(
        symbol="BTC/USD",
        bars=bars,
        start=bars.index[0].to_pydatetime(),
        end=bars.index[-1].to_pydatetime(),
        donchian_lookbacks=[24, 48],
    )

    assert len(prepared.fast_regime_series) == len(bars)
    assert "atr_14" in prepared.indicators
    assert "atr_14_mean_20" in prepared.indicators
    assert "vwap_24h" in prepared.indicators
    assert "donchian_close_24" in prepared.indicators
    assert "donchian_high_48" in prepared.indicators


def test_harness_runs_two_configs_and_uses_risk_manager(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    bars = _bars()
    prepared = prepare_intraday_data(
        symbol="BTC/USD",
        bars=bars,
        start=bars.index[0].to_pydatetime(),
        end=bars.index[-1].to_pydatetime(),
        donchian_lookbacks=[24, 48],
    )
    import backtest.fast_intraday_sweeper as sweeper_mod

    calls = []
    original_validate = sweeper_mod.RiskManager.validate_signal

    def _spy_validate(self, signal, portfolio_state):
        calls.append(signal)
        return original_validate(self, signal, portfolio_state)

    monkeypatch.setattr(sweeper_mod.RiskManager, "validate_signal", _spy_validate)
    monkeypatch.setattr(
        sweeper_mod.DonchianBreakoutStrategy,
        "evaluate",
        lambda _self, ctx: _fake_signal(ctx) if len(ctx.bars_5m) > 60 else None,
    )

    rows = DonchianFastSweepHarness(prepared).run_configs(
        [
            {"donchian_lookback_bars": 24, "commission_pct": 0.0025},
            {"donchian_lookback_bars": 48, "commission_pct": 0.0015},
        ]
    )
    DonchianFastSweepHarness(prepared).write_outputs(rows, tmp_path)

    assert len(rows) == 2
    assert calls
    assert rows[0]["strategy"] == "donchian_breakout"
    assert rows[0]["bars_checked"] > 0
    assert (tmp_path / "sweep_summary.csv").exists()
    assert (tmp_path / "sweep_summary.json").exists()
    assert (tmp_path / "top_candidates.json").exists()
    assert (tmp_path / "run_metadata.json").exists()


def test_classification_and_exact_command_generation():
    rejected = classify_result({"net_pnl": -1.0, "trade_count": 20, "same_bar_exits": 0})
    viable = classify_result(
        {
            "net_pnl": 10.0,
            "gross_pnl": 15.0,
            "fees": 2.0,
            "trade_count": 10,
            "same_bar_exits": 0,
            "average_net_trade": 1.0,
            "profit_factor": 2.0,
            "commission_pct": 0.0025,
        }
    )
    payload = top_candidate_payload(
        {
            "params_json": json.dumps({"donchian_lookback_bars": 24, "commission_pct": 0.0025}),
            "commission_pct": 0.0025,
            "classification": viable,
            "promotion_score": 1.0,
        },
        rank=1,
    )

    assert rejected == "rejected_negative"
    assert viable == "tier_1_viable"
    assert "--donchian-lookback-bars 24" in payload["exact_validation_command"]
    assert "--start 2025-11-18" in payload["exact_validation_command"]


def test_expand_grid_combines_fixed_and_grid_values():
    configs = expand_grid({"fixed": {"a": 1}, "grid": {"b": [2, 3], "c": ["x", "y"]}})

    assert configs == [
        {"a": 1, "b": 2, "c": "x"},
        {"a": 1, "b": 2, "c": "y"},
        {"a": 1, "b": 3, "c": "x"},
        {"a": 1, "b": 3, "c": "y"},
    ]


def test_fast_sweep_cli_writes_outputs(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    grid_path = tmp_path / "grid.json"
    grid_path.write_text(
        json.dumps(
            {
                "strategy": "donchian_breakout",
                "grid": {
                    "donchian_lookback_bars": [24, 48],
                    "commission_pct": [0.0025],
                },
            }
        )
    )
    out_dir = tmp_path / "out"
    bars = _bars()
    import backtest.fast_intraday_sweeper as sweeper_mod
    from backtest.backtester import AllocationBacktester

    monkeypatch.setattr(AllocationBacktester, "fetch_intraday_bars", lambda *_args, **_kwargs: bars)
    monkeypatch.setattr(
        sweeper_mod.DonchianBreakoutStrategy,
        "evaluate",
        lambda _self, ctx: _fake_signal(ctx) if len(ctx.bars_5m) > 60 else None,
    )

    run_fast_sweep_cli(
        [
            "--symbols",
            "BTC/USD",
            "--start",
            "2026-02-18",
            "--end",
            "2026-05-18",
            "--strategy",
            "donchian_breakout",
            "--signal-timeframe",
            "5m",
            "--fast-regime-only",
            "--sweep-config",
            str(grid_path),
            "--output-dir",
            str(out_dir),
        ]
    )

    summary = pd.read_csv(out_dir / "sweep_summary.csv")
    top = json.loads((out_dir / "top_candidates.json").read_text())
    metadata = json.loads((out_dir / "run_metadata.json").read_text())

    assert len(summary) == 2
    assert "bars_checked" in summary.columns
    assert top[0]["exact_dev_command"].startswith("ASSET_MARKET=crypto python main.py --backtest")
    assert metadata["hmm_skipped"] is True
