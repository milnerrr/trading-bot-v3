#!/usr/bin/env python3
"""Run EMA momentum tuning sweeps and summarize backtest_logs output."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]


@dataclass
class EmaParams:
    adx_min: Optional[float] = None
    volume_multiple: Optional[float] = None
    atr_tp_multiple: Optional[float] = None
    atr_stop_multiple: Optional[float] = None
    cooldown_bars: Optional[int] = None
    allow_bear_bounce: Optional[bool] = None
    exit_mode: Optional[str] = None
    trailing_atr_multiple: Optional[float] = None
    fee_edge_atr_multiple: Optional[float] = None
    label: str = ""

    def cli_args(self) -> List[str]:
        out: List[str] = []
        if self.adx_min is not None:
            out.extend(["--ema-adx-min", str(self.adx_min)])
        if self.volume_multiple is not None:
            out.extend(["--ema-volume-multiple", str(self.volume_multiple)])
        if self.atr_tp_multiple is not None:
            out.extend(["--ema-atr-tp-multiple", str(self.atr_tp_multiple)])
        if self.atr_stop_multiple is not None:
            out.extend(["--ema-atr-stop-multiple", str(self.atr_stop_multiple)])
        if self.cooldown_bars is not None:
            out.extend(["--ema-cooldown-bars", str(self.cooldown_bars)])
        if self.allow_bear_bounce is not None:
            out.extend(["--ema-allow-bear-bounce", "true" if self.allow_bear_bounce else "false"])
        if self.exit_mode is not None:
            out.extend(["--ema-exit-mode", str(self.exit_mode)])
        if self.trailing_atr_multiple is not None:
            out.extend(["--ema-trailing-atr-multiple", str(self.trailing_atr_multiple)])
        if self.fee_edge_atr_multiple is not None:
            out.extend(["--ema-fee-edge-atr-multiple", str(self.fee_edge_atr_multiple)])
        return out

    def summary(self) -> str:
        if self.label:
            return self.label
        parts = []
        if self.adx_min is not None:
            parts.append(f"adx={self.adx_min}")
        if self.volume_multiple is not None:
            parts.append(f"vol={self.volume_multiple}")
        if self.atr_tp_multiple is not None:
            parts.append(f"tp={self.atr_tp_multiple}")
        if self.atr_stop_multiple is not None:
            parts.append(f"stop={self.atr_stop_multiple}")
        if self.cooldown_bars is not None:
            parts.append(f"cd={self.cooldown_bars}")
        if self.allow_bear_bounce is not None:
            parts.append(f"bear={self.allow_bear_bounce}")
        return ",".join(parts) if parts else "baseline"


@dataclass
class RunResult:
    params: EmaParams
    output_dir: str
    metrics: Dict[str, Any] = field(default_factory=dict)
    attribution: Dict[str, int] = field(default_factory=dict)
    regime_pnl: Dict[str, float] = field(default_factory=dict)

    @property
    def trade_count(self) -> int:
        return int(self.metrics.get("trade_count", 0))

    @property
    def net_pnl(self) -> float:
        return float(self.metrics.get("net_pnl", 0.0))

    @property
    def profit_factor(self) -> float:
        return float(self.metrics.get("profit_factor", 0.0))


def _latest_log_dir(before: set[str]) -> Path:
    root = REPO_ROOT / "backtest_logs"
    dirs = [p for p in root.iterdir() if p.is_dir() and p.name.endswith("_BTC_USD")]
    new_dirs = [p for p in dirs if p.name not in before]
    if new_dirs:
        return max(new_dirs, key=lambda p: p.stat().st_mtime)
    if dirs:
        return max(dirs, key=lambda p: p.stat().st_mtime)
    raise FileNotFoundError("No backtest_logs/*_BTC_USD directory found")


def _parse_run(log_dir: Path) -> tuple[Dict[str, Any], Dict[str, int], Dict[str, float]]:
    meta = json.loads((log_dir / "run_metadata.json").read_text(encoding="utf-8"))
    sq = dict(meta.get("strategy_quality") or {})
    disc = dict(meta.get("discrete_engine") or {})
    risk_rej = dict(disc.get("risk_rejected") or {})
    rejected_by = dict(disc.get("rejected_by_reason") or {})

    metrics = {
        "final_equity": float(sq.get("net_pnl", 0.0)) + float(meta.get("initial_capital", 2000.0)),
        "net_pnl": float(sq.get("net_pnl", 0.0)),
        "gross_pnl": float(sq.get("gross_pnl", 0.0)),
        "fees": float(sq.get("fees", 0.0)),
        "trade_count": int(sq.get("trade_count", 0)),
        "net_win_rate": float(sq.get("net_win_rate", 0.0)),
        "profit_factor": float(sq.get("profit_factor", 0.0)),
        "profit_factor_raw": sq.get("profit_factor_raw", sq.get("profit_factor", 0.0)),
        "average_net_trade": float(sq.get("average_trade_net", 0.0)),
        "stop_count": int(sq.get("stop_count", 0)),
        "take_profit_count": int(sq.get("take_profit_count", 0)),
        "same_bar_exits": int(sq.get("same_bar_exits", 0)),
        "rejected_signals": int(disc.get("rejected_signals", 0)),
        "fee_edge_rejections": int(risk_rej.get("take_profit_below_fee_floor", 0))
        + int(rejected_by.get("fee_edge", 0)),
        "position_size_rejections": int(risk_rej.get("position_size_zero", 0)),
    }

    attribution: Dict[str, int] = {}
    attrib_path = log_dir / "strategy_filter_attribution.csv"
    if attrib_path.exists():
        df = pd.read_csv(attrib_path)
        ema = df[df["strategy_id"] == "ema_momentum"]
        for _, row in ema.iterrows():
            attribution[str(row["filter_name"])] = int(row["count"])

    regime_pnl: Dict[str, float] = {"BullTrend": 0.0, "BearTrend": 0.0, "other": 0.0}
    trade_path = log_dir / "trade_log.csv"
    if trade_path.exists() and trade_path.stat().st_size > 0:
        trades = pd.read_csv(trade_path)
        if not trades.empty and "net_pnl" in trades.columns:
            fr_col = None
            for c in ("meta_fast_regime", "fast_regime", "metadata_fast_regime"):
                if c in trades.columns:
                    fr_col = c
                    break
            if fr_col is None and "metadata" in trades.columns:

                def _fr(meta_raw: Any) -> str:
                    try:
                        m = json.loads(meta_raw) if isinstance(meta_raw, str) else {}
                        return str(m.get("fast_regime", "other"))
                    except Exception:
                        return "other"

                trades = trades.copy()
                trades["_fr"] = trades["metadata"].map(_fr)
                fr_col = "_fr"
            if fr_col is not None:
                for regime, grp in trades.groupby(fr_col):
                    key = str(regime)
                    if "Bull" in key:
                        regime_pnl["BullTrend"] += float(grp["net_pnl"].sum())
                    elif "Bear" in key:
                        regime_pnl["BearTrend"] += float(grp["net_pnl"].sum())
                    else:
                        regime_pnl["other"] += float(grp["net_pnl"].sum())

    return metrics, attribution, regime_pnl


def run_backtest(*, start: str, end: str, params: EmaParams, env: Dict[str, str]) -> RunResult:
    root = REPO_ROOT / "backtest_logs"
    before = {p.name for p in root.glob("*_BTC_USD")} if root.exists() else set()
    cmd = [
        sys.executable,
        "main.py",
        "--backtest",
        "--asset-market",
        "crypto",
        "--symbols",
        "BTC/USD",
        "--start",
        start,
        "--end",
        end,
        "--mode",
        "validation",
        "--strategy",
        "ema_momentum",
        "--signal-timeframe",
        "5m",
        "--commission-pct",
        "0.0025",
        "--fast-regime-only",
        "--compare",
        *params.cli_args(),
    ]
    subprocess.run(cmd, cwd=str(REPO_ROOT), env=env, check=True)
    log_dir = _latest_log_dir(before)
    metrics, attribution, regime_pnl = _parse_run(log_dir)
    return RunResult(params=params, output_dir=str(log_dir), metrics=metrics, attribution=attribution, regime_pnl=regime_pnl)


def main() -> None:
    parser = argparse.ArgumentParser(description="EMA momentum tuning sweeps")
    parser.add_argument("--start", default="2026-02-18")
    parser.add_argument("--end", default="2026-05-18")
    parser.add_argument(
        "--phase",
        choices=[
            "baseline",
            "adx",
            "volume",
            "tp",
            "stop",
            "cooldown",
            "bear",
            "combined",
            "all-one-factor",
            "tp-extended",
            "exit-mode",
            "trailing",
            "v2-pipeline",
        ],
        required=True,
    )
    parser.add_argument("--results-json", default="data/tuning/ema_dev_results.json")
    parser.add_argument(
        "--reset",
        action="store_true",
        help="Discard prior results file before this phase (use when restarting tuning).",
    )
    args = parser.parse_args()

    env = os.environ.copy()
    env["ASSET_MARKET"] = "crypto"

    results_path = REPO_ROOT / args.results_json
    results_path.parent.mkdir(parents=True, exist_ok=True)
    existing: List[Dict[str, Any]] = []
    if results_path.exists() and not args.reset:
        existing = json.loads(results_path.read_text(encoding="utf-8"))
    elif args.reset and results_path.exists():
        results_path.unlink()

    if args.phase == "v2-pipeline":
        for sub, reset in (
            ("baseline", True),
            ("tp-extended", False),
            ("exit-mode", False),
            ("trailing", False),
            ("bear", False),
        ):
            argv = [
                sys.executable,
                str(Path(__file__).resolve()),
                "--phase",
                sub,
                "--start",
                args.start,
                "--end",
                args.end,
                "--results-json",
                args.results_json,
            ]
            if reset:
                argv.append("--reset")
            subprocess.run(argv, cwd=str(REPO_ROOT), env=env, check=True)
        return

    if args.phase == "all-one-factor":
        for sub in ("baseline", "adx", "volume", "tp", "stop", "cooldown", "bear"):
            sub_args = argparse.Namespace(**{**vars(args), "phase": sub, "reset": sub == "baseline"})
            argv = [
                sys.executable,
                str(Path(__file__).resolve()),
                "--phase",
                sub,
                "--start",
                args.start,
                "--end",
                args.end,
                "--results-json",
                args.results_json,
            ]
            if sub == "baseline":
                argv.append("--reset")
            subprocess.run(argv, cwd=str(REPO_ROOT), env=env, check=True)
        return

    runs: List[EmaParams] = []
    if args.phase == "baseline":
        runs = [EmaParams(label="baseline")]
    elif args.phase == "adx":
        runs = [EmaParams(adx_min=a, label=f"adx={a}") for a in (15, 18, 20, 22, 25, 30)]
    elif args.phase == "volume":
        runs = [EmaParams(volume_multiple=v, label=f"vol={v}") for v in (1.0, 1.1, 1.25, 1.5)]
    elif args.phase == "tp":
        runs = [EmaParams(atr_tp_multiple=t, label=f"tp={t}") for t in (0.75, 1.0, 1.25, 1.5, 2.0)]
    elif args.phase == "tp-extended":
        runs = [
            EmaParams(atr_tp_multiple=t, exit_mode="atr_tp", label=f"tp={t}")
            for t in (1.25, 1.5, 1.75, 2.0, 2.5, 3.0)
        ]
    elif args.phase == "exit-mode":
        runs = [
            EmaParams(exit_mode=m, label=f"exit={m}")
            for m in ("atr_tp", "ema_cross_exit", "trailing_atr")
        ]
    elif args.phase == "trailing":
        runs = [
            EmaParams(exit_mode="trailing_atr", trailing_atr_multiple=t, label=f"trail={t}")
            for t in (1.0, 1.5, 2.0)
        ]
    elif args.phase == "stop":
        runs = [EmaParams(atr_stop_multiple=s, label=f"stop={s}") for s in (0.75, 1.0, 1.25, 1.5)]
    elif args.phase == "cooldown":
        runs = [EmaParams(cooldown_bars=c, label=f"cd={c}") for c in (0, 3, 6, 12)]
    elif args.phase == "bear":
        runs = [
            EmaParams(allow_bear_bounce=True, label="bear=true"),
            EmaParams(allow_bear_bounce=False, label="bear=false"),
        ]
    elif args.phase == "combined":
        runs = []
        for a in (18, 20, 22):
            for v in (1.0, 1.1, 1.25):
                for t in (1.0, 1.25, 1.5):
                    for s in (0.75, 1.0, 1.25):
                        runs.append(
                            EmaParams(
                                adx_min=a,
                                volume_multiple=v,
                                atr_tp_multiple=t,
                                atr_stop_multiple=s,
                                cooldown_bars=3,
                                allow_bear_bounce=False,
                                label=f"adx={a},vol={v},tp={t},stop={s},cd=3,bear=false",
                            )
                        )

    for p in runs:
        print(f"Running {p.summary()} ...", flush=True)
        res = run_backtest(start=args.start, end=args.end, params=p, env=env)
        row = {
            "phase": args.phase,
            "window": f"{args.start}/{args.end}",
            "params": p.summary(),
            "output_dir": res.output_dir,
            "metrics": res.metrics,
            "attribution": res.attribution,
            "regime_pnl": res.regime_pnl,
        }
        existing.append(row)
        results_path.write_text(json.dumps(existing, indent=2), encoding="utf-8")
        pf_raw = res.metrics.get("profit_factor_raw", res.profit_factor)
        pf_txt = "inf" if pf_raw == "inf" else f"{float(pf_raw):.2f}"
        tp_pass = res.attribution.get("tp_distance_pass", 0)
        fee_pass = res.attribution.get("fee_edge_pass", 0)
        print(
            f"  net_pnl={res.net_pnl:.2f} trades={res.trade_count} pf={pf_txt} "
            f"tp_pass={tp_pass} fee_pass={fee_pass} same_bar={res.metrics.get('same_bar_exits', 0)}",
            flush=True,
        )


if __name__ == "__main__":
    main()
