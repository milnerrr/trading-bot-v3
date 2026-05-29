"""Writers for walk-forward artifacts."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd


class ReportWriter:
    """Persist run artifacts into output/backtests/{run_id}."""

    def __init__(self, output_root: str) -> None:
        self.output_root = Path(output_root)

    def write(self, run_id: str, payload: dict[str, Any]) -> Path:
        run_dir = self.output_root / run_id
        run_dir.mkdir(parents=True, exist_ok=True)

        self._write_json(run_dir / "run_config.json", payload["run_config"])
        self._write_df(run_dir / "walk_forward_folds.csv", payload["walk_forward_folds"])
        self._write_df(run_dir / "selected_params_by_fold.csv", payload["selected_params_by_fold"])
        self._write_df(run_dir / "parameter_surface.csv", payload["parameter_surface"])
        self._write_df(run_dir / "trades.csv", payload["trades"])
        if "vwap_diagnostic" in payload:
            self._write_df(run_dir / "vwap_diagnostic.csv", payload["vwap_diagnostic"])
        self._write_df(run_dir / "daily_equity.csv", payload["daily_equity"])
        self._write_df(run_dir / "fold_metrics.csv", payload["fold_metrics"])
        self._write_json(run_dir / "aggregate_metrics.json", payload["aggregate_metrics"])
        if "parity_replay_report" in payload:
            self._write_json(run_dir / "parity_replay_report.json", payload["parity_replay_report"])
        return run_dir

    @staticmethod
    def _write_df(path: Path, data: Any) -> None:
        if isinstance(data, pd.DataFrame):
            df = data
        else:
            df = pd.DataFrame(data)
        df.to_csv(path, index=False)

    @staticmethod
    def _write_json(path: Path, data: dict[str, Any]) -> None:
        path.write_text(json.dumps(data, indent=2, default=str), encoding="utf-8")
