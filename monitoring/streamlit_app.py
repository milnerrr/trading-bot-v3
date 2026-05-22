"""Streamlit UI for live monitoring dashboard."""

from __future__ import annotations

import time
from pathlib import Path

import streamlit as st

try:
    from monitoring.dashboard import read_dashboard_state
except ModuleNotFoundError:
    # Supports running from inside the monitoring directory.
    from dashboard import read_dashboard_state

ROOT_DIR = Path(__file__).resolve().parents[1]
STATE_PATH = str(ROOT_DIR / "data" / "monitoring" / "dashboard_state.json")


def main() -> None:
    st.set_page_config(page_title="Trading Monitor", layout="wide")
    st.title("Trading Monitor")
    refresh = st.sidebar.slider("Refresh seconds", min_value=1, max_value=30, value=5, step=1)
    auto_refresh = st.sidebar.checkbox("Auto refresh", value=True)

    state = read_dashboard_state(STATE_PATH)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Regime", f"{state.regime} ({state.probability:.0%})")
    c2.metric("Equity", f"${state.equity:,.2f}")
    c3.metric("Daily P&L", f"${state.daily_pnl:,.2f}", f"{state.daily_pnl_pct:+.2%}")
    c4.metric("Leverage", f"{state.leverage:.2f}x")

    st.subheader("Risk")
    st.progress(min(max(state.daily_dd / max(state.daily_dd_limit, 1e-9), 0.0), 1.0),
                text=f"Daily DD {state.daily_dd:.2%} / {state.daily_dd_limit:.2%}")
    st.progress(min(max(state.peak_dd / max(state.peak_dd_limit, 1e-9), 0.0), 1.0),
                text=f"Peak DD {state.peak_dd:.2%} / {state.peak_dd_limit:.2%}")

    st.subheader("Positions")
    st.dataframe(state.positions if state.positions else [], use_container_width=True)

    st.subheader("Recent Signals")
    st.dataframe(state.recent_signals if state.recent_signals else [], use_container_width=True)

    st.subheader("System")
    st.write(
        {
            "data_ok": state.data_ok,
            "api_ok": state.api_ok,
            "api_latency_ms": state.api_latency_ms,
            "hmm_last_trained": state.hmm_last_trained,
            "mode": state.mode,
        }
    )

    if auto_refresh:
        time.sleep(refresh)
        st.rerun()


if __name__ == "__main__":
    main()
