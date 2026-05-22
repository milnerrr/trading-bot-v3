"""Rich terminal dashboard and Streamlit state helpers."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

try:
    from rich.console import Group
    from rich.live import Live
    from rich.panel import Panel
    from rich.progress_bar import ProgressBar
    from rich.table import Table
    from rich.text import Text
except ModuleNotFoundError:  # pragma: no cover
    class Text:  # type: ignore[no-redef]
        def __init__(self, value: str = "") -> None:
            self.value = value

        def append(self, value: str, **__: Any) -> None:
            self.value += str(value)

        def __str__(self) -> str:
            return self.value

    class Table:  # type: ignore[no-redef]
        @staticmethod
        def grid(expand: bool = True) -> "Table":
            _ = expand
            return Table()

        def add_row(self, *_: Any, **__: Any) -> None:
            return

    class ProgressBar:  # type: ignore[no-redef]
        def __init__(self, *_: Any, **__: Any) -> None:
            pass

    class Panel:  # type: ignore[no-redef]
        def __init__(self, renderable: Any, title: str = "") -> None:
            self.renderable = renderable
            self.title = title

    class Group(tuple):  # type: ignore[no-redef]
        def __new__(cls, *args: Any) -> "Group":
            return tuple.__new__(cls, args)

    class Live:  # type: ignore[no-redef]
        def __init__(self, *_: Any, **__: Any) -> None:
            pass

        def __enter__(self) -> "Live":
            return self

        def __exit__(self, *_: Any) -> None:
            return

        def update(self, *_: Any, **__: Any) -> None:
            return


@dataclass
class RichDashboardState:
    regime: str = "UNKNOWN"
    probability: float = 0.0
    stability_bars: int = 0
    flicker_change_count: int = 0
    flicker_rate: float = 0.0
    flicker_window: int = 20
    equity: float = 0.0
    daily_pnl: float = 0.0
    daily_pnl_pct: float = 0.0
    allocation_pct: float = 0.0
    leverage: float = 1.0
    positions: List[Dict[str, Any]] = field(default_factory=list)
    recent_signals: List[Dict[str, Any]] = field(default_factory=list)
    daily_dd: float = 0.0
    daily_dd_limit: float = 0.03
    peak_dd: float = 0.0
    peak_dd_limit: float = 0.10
    data_ok: bool = True
    api_ok: bool = True
    api_latency_ms: float = 0.0
    hmm_last_trained: str = "unknown"
    mode: str = "PAPER"


class TradingDashboard:
    """Terminal UI refreshed every 5 seconds."""

    def __init__(self, refresh_seconds: int = 5) -> None:
        self.refresh_seconds = int(refresh_seconds)

    def render(self, s: RichDashboardState) -> Panel:
        regime_line = Text()
        regime_line.append(f"{s.regime} ({s.probability:.0%})", style="bold cyan")
        regime_line.append(f" | Stability: {s.stability_bars} bars")
        regime_line.append(
            f" | Flicker: {s.flicker_change_count} chg / {s.flicker_window} (rate={s.flicker_rate:.2%})"
        )

        portfolio = Table.grid(expand=True)
        portfolio.add_row(f"Equity: ${s.equity:,.2f} | Daily: ${s.daily_pnl:,.2f} ({s.daily_pnl_pct:+.2%})")
        portfolio.add_row(f"Allocation: {s.allocation_pct:.0%} | Leverage: {s.leverage:.2f}x")

        positions_tbl = Table.grid(expand=True)
        for p in s.positions[:6]:
            positions_tbl.add_row(
                f"{p.get('symbol', '?')} | {p.get('side', '?').upper()} | ${p.get('price', 0):.2f} "
                f"| {p.get('pnl_pct', 0):+.1%} | Stop: ${p.get('stop', 0):.2f} | {p.get('holding', '-')}"
            )
        if not s.positions:
            positions_tbl.add_row("No open positions")

        sig_tbl = Table.grid(expand=True)
        for sig in s.recent_signals[:5]:
            sig_tbl.add_row(
                f"{sig.get('time', '--:--')} | {sig.get('symbol', '?')} | "
                f"{sig.get('action', 'n/a')} | {sig.get('regime', 'unknown')}"
            )
        if not s.recent_signals:
            sig_tbl.add_row("No recent signals")

        risk_table = Table.grid(expand=True)
        daily_style = "green" if s.daily_dd < s.daily_dd_limit else "red"
        peak_style = "green" if s.peak_dd < s.peak_dd_limit else "red"
        risk_table.add_row(f"Daily DD: {s.daily_dd:.1%}/{s.daily_dd_limit:.1%}",
                           f"From Peak: {s.peak_dd:.1%}/{s.peak_dd_limit:.1%}")
        risk_table.add_row(
            ProgressBar(total=100, completed=min(
                max((s.daily_dd / max(s.daily_dd_limit, 1e-9)) * 100, 0), 100), complete_style=daily_style),
            ProgressBar(total=100, completed=min(
                max((s.peak_dd / max(s.peak_dd_limit, 1e-9)) * 100, 0), 100), complete_style=peak_style),
        )

        system = Table.grid(expand=True)
        system.add_row(
            f"Data: {'OK' if s.data_ok else 'DOWN'} | API: {'OK' if s.api_ok else 'DOWN'} {s.api_latency_ms:.0f}ms "
            f"| HMM: {s.hmm_last_trained} | {s.mode}"
        )

        body = Group(
            Panel(regime_line, title="REGIME"),
            Panel(portfolio, title="PORTFOLIO"),
            Panel(positions_tbl, title="POSITIONS"),
            Panel(sig_tbl, title="RECENT SIGNALS"),
            Panel(risk_table, title="RISK STATUS"),
            Panel(system, title="SYSTEM"),
        )
        return Panel(body, title="TRADING MONITOR")

    def run_live(self, state_provider: Any) -> None:
        refresh_per_second = max(1, int(1 / max(self.refresh_seconds, 1)))
        with Live(self.render(state_provider()), refresh_per_second=refresh_per_second, screen=False) as live:
            while True:
                live.update(self.render(state_provider()))


def write_dashboard_state(path: str, state: RichDashboardState) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    payload = asdict(state)
    payload["updated_at"] = datetime.now(timezone.utc).isoformat()
    p.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")


def read_dashboard_state(path: str) -> RichDashboardState:
    p = Path(path)
    if not p.exists():
        return RichDashboardState()
    data = json.loads(p.read_text(encoding="utf-8"))
    data.pop("updated_at", None)
    data.setdefault("flicker_change_count", 0)
    return RichDashboardState(**data)
