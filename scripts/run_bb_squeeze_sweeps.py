"""Run BB-Keltner squeeze development-window sweeps and collect metrics."""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple

import pandas as pd


REPO_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = REPO_ROOT / "data" / "tuning"
LOG_DIR = OUTPUT_DIR / "bb_squeeze_sweep_logs"
CSV_PATH = OUTPUT_DIR / "bb_squeeze_dev_results.csv"
JSON_PATH = OUTPUT_DIR / "bb_squeeze_dev_results.json"

BASE_ARGS = [
    "main.py",
    "--backtest",
    "--asset-market",
    "crypto",
    "--symbols",
    "BTC/USD",
    "--start",
    "2026-02-18",
    "--end",
    "2026-05-18",
    "--mode",
    "validation",
    "--strategy",
    "bb_squeeze",
    "--signal-timeframe",
    "5m",
    "--commission-pct",
    "0.0025",
    "--fast-regime-only",
    "--compare",
]

FIELDNAMES = [
    "phase",
    "window",
    "params",
    "output_dir",
    "final_equity",
    "net_pnl",
    "gross_pnl",
    "fees",
    "trade_count",
    "net_win_rate",
    "profit_factor",
    "average_net_trade",
    "max_drawdown",
    "stop_count",
    "take_profit_count",
    "time_stop_count",
    "trailing_stop_count",
    "same_bar_exits",
    "rejected_signals",
    "fee_edge_rejections",
    "position_size_rejections",
    "bars_checked",
    "regime_pass",
    "squeeze_on_seen",
    "squeeze_release_pass",
    "close_above_upper_bb_pass",
    "rsi_pass",
    "volume_pass",
    "tp_distance_pass",
    "fee_edge_pass",
    "signal_emitted",
    "risk_approved",
    "executed",
    "started_at_utc",
    "log_path",
]


def _round1_runs() -> List[Tuple[str, Dict[str, Any], List[str]]]:
    runs: List[Tuple[str, Dict[str, Any], List[str]]] = [
        ("baseline", {}, []),
    ]
    sweep_defs = [
        ("atr_tp_multiple", "--bb-atr-tp-multiple", [1.5, 2.0, 2.5, 3.0]),
        ("atr_stop_multiple", "--bb-atr-stop-multiple", [1.0, 1.25, 1.5, 2.0]),
        ("volume_multiple", "--bb-volume-multiple", [1.25, 1.5, 2.0, 2.5]),
        ("rsi_min", "--bb-rsi-min", [45, 50, 55, 60]),
        ("kc_atr_multiple", "--kc-atr-multiple", [1.25, 1.5, 1.75, 2.0]),
        ("max_hold_bars", "--bb-max-hold-bars", [24, 48, 72, 96]),
    ]
    for name, flag, values in sweep_defs:
        for value in values:
            runs.append((name, {name: value}, [flag, str(value)]))
    return runs


def _kc_tp_runs() -> List[Tuple[str, Dict[str, Any], List[str]]]:
    runs: List[Tuple[str, Dict[str, Any], List[str]]] = []
    for kc_value in (1.75, 2.0):
        for tp_value in (2.5, 3.0):
            params = {"kc_atr_multiple": kc_value, "atr_tp_multiple": tp_value}
            runs.append(
                (
                    "combined_kc_tp",
                    params,
                    [
                        "--kc-atr-multiple",
                        str(kc_value),
                        "--bb-atr-tp-multiple",
                        str(tp_value),
                    ],
                )
            )
    return runs


def _runs(suite: str) -> List[Tuple[str, Dict[str, Any], List[str]]]:
    if suite == "kc-tp":
        return _kc_tp_runs()
    return _round1_runs()


def _latest_output_dir() -> str:
    candidates = list((REPO_ROOT / "backtest_logs").glob("*_BTC_USD"))
    if not candidates:
        return ""
    return str(max(candidates, key=lambda p: p.stat().st_mtime).relative_to(REPO_ROOT))


def _extract_output_dir(text: str) -> str:
    matches = re.findall(r"Backtest logs saved:\s*(\S+)", text)
    if matches:
        return matches[-1]
    return _latest_output_dir()


def _read_csv_last_equity(out_dir: Path) -> float:
    eq_path = out_dir / "equity_curve.csv"
    if not eq_path.exists():
        return 0.0
    eq = pd.read_csv(eq_path)
    if eq.empty or "equity" not in eq:
        return 0.0
    return float(eq["equity"].iloc[-1])


def _collect_metrics(phase: str, params: Dict[str, Any], output_dir: str) -> Dict[str, Any]:
    out_dir = REPO_ROOT / output_dir
    meta_path = out_dir / "run_metadata.json"
    meta: Dict[str, Any] = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    quality = dict(meta.get("strategy_quality") or {})
    discrete = dict(meta.get("discrete_engine") or {})
    diag = dict((meta.get("strategy_diagnostics") or {}).get("bb_keltner_squeeze") or {})
    risk_rejected = dict(discrete.get("risk_rejected") or {})
    return {
        "phase": phase,
        "window": "2026-02-18:2026-05-18",
        "params": json.dumps(params, sort_keys=True),
        "output_dir": output_dir,
        "final_equity": _read_csv_last_equity(out_dir),
        "net_pnl": float(quality.get("net_pnl", 0.0)),
        "gross_pnl": float(quality.get("gross_pnl", 0.0)),
        "fees": float(quality.get("fees", 0.0)),
        "trade_count": int(quality.get("trade_count", 0)),
        "net_win_rate": float(quality.get("net_win_rate", 0.0)),
        "profit_factor": float(quality.get("profit_factor", 0.0)),
        "average_net_trade": float(quality.get("average_trade_net", 0.0)),
        "max_drawdown": float(quality.get("max_drawdown", 0.0)),
        "stop_count": int(quality.get("stop_count", 0)),
        "take_profit_count": int(quality.get("take_profit_count", 0)),
        "time_stop_count": int(diag.get("time_stop_hit", 0)),
        "trailing_stop_count": int(diag.get("trailing_stop_hit", 0)),
        "same_bar_exits": int(quality.get("same_bar_exits", discrete.get("same_bar_exits", 0))),
        "rejected_signals": int(discrete.get("rejected_signals", 0)),
        "fee_edge_rejections": int(risk_rejected.get("fee_edge", 0)),
        "position_size_rejections": int(risk_rejected.get("position_size_zero", 0)),
        "bars_checked": int(diag.get("bars_checked", 0)),
        "regime_pass": int(diag.get("regime_pass", 0)),
        "squeeze_on_seen": int(diag.get("squeeze_on_seen", 0)),
        "squeeze_release_pass": int(diag.get("squeeze_release_pass", 0)),
        "close_above_upper_bb_pass": int(diag.get("close_above_upper_bb_pass", 0)),
        "rsi_pass": int(diag.get("rsi_pass", 0)),
        "volume_pass": int(diag.get("volume_pass", 0)),
        "tp_distance_pass": int(diag.get("tp_distance_pass", 0)),
        "fee_edge_pass": int(diag.get("fee_edge_pass", 0)),
        "signal_emitted": int(diag.get("signal_emitted", 0)),
        "risk_approved": int(diag.get("risk_approved", 0)),
        "executed": int(diag.get("executed", 0)),
    }


def _write_results(rows: Iterable[Dict[str, Any]]) -> None:
    rows = list(rows)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    with CSV_PATH.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
        writer.writeheader()
        writer.writerows(rows)
    JSON_PATH.write_text(json.dumps(rows, indent=2, default=str), encoding="utf-8")


def main(argv: List[str]) -> int:
    parser = argparse.ArgumentParser(description="Run BB squeeze development-window sweeps.")
    parser.add_argument("--suite", choices=["round1", "kc-tp"], default="round1")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--start-index", type=int, default=0)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args(argv)

    all_runs = _runs(args.suite)
    selected = all_runs[max(0, args.start_index):]
    if args.limit > 0:
        selected = selected[: args.limit]
    for idx, (phase, params, extra_args) in enumerate(selected, start=max(0, args.start_index)):
        cmd = [sys.executable, *BASE_ARGS, *extra_args]
        print(f"[{idx + 1}/{len(all_runs)}] {phase} {params}: {' '.join(cmd)}", flush=True)
        if args.dry_run:
            continue
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        LOG_DIR.mkdir(parents=True, exist_ok=True)
        safe_phase = phase.replace("/", "_")
        safe_params = "_".join(f"{k}-{v}" for k, v in params.items()) or "default"
        log_path = LOG_DIR / f"{idx:02d}_{safe_phase}_{safe_params}.log"
        env = dict(os.environ)
        env["ASSET_MARKET"] = "crypto"
        started = datetime.now(timezone.utc)
        proc = subprocess.run(
            cmd,
            cwd=REPO_ROOT,
            env=env,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            check=False,
        )
        log_path.write_text(proc.stdout, encoding="utf-8")
        if proc.returncode != 0:
            raise SystemExit(f"run failed with exit={proc.returncode}; see {log_path}")
        output_dir = _extract_output_dir(proc.stdout)
        row = _collect_metrics(phase, params, output_dir)
        row["started_at_utc"] = started.isoformat()
        row["log_path"] = str(log_path.relative_to(REPO_ROOT))
        existing: List[Dict[str, Any]] = []
        if JSON_PATH.exists():
            existing = json.loads(JSON_PATH.read_text(encoding="utf-8"))
        existing.append(row)
        _write_results(existing)
        print(
            "  -> trades={trade_count} net={net_pnl:.2f} final={final_equity:.2f} "
            "signals={signal_emitted} executed={executed} out={output_dir}".format(**row),
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
