"""Smoke tests for research event studies."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[1]


def test_trend_pullback_study_synthetic_outputs():
    proc = subprocess.run(
        [
            sys.executable,
            str(REPO / "scripts" / "research" / "run_trend_pullback_event_study.py"),
            "--synthetic",
        ],
        cwd=str(REPO),
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert proc.returncode == 0, proc.stderr + proc.stdout
    out = REPO / "data" / "research"
    assert (out / "trend_pullback_event_study.csv").exists()
    summary = pd.read_csv(out / "trend_pullback_event_summary.csv")
    assert len(summary) > 0
    assert "sample_count" in summary.columns
    assert "mean_forward_return" in summary.columns
    report = (out / "trend_pullback_event_report.md").read_text(encoding="utf-8")
    assert "## Question" in report
    assert "## Recommendation" in report
    regime = json.loads((out / "trend_pullback_regime_breakdown.json").read_text())
    assert isinstance(regime, dict)
