from __future__ import annotations

from monitoring.dashboard import RichDashboardState, read_dashboard_state, write_dashboard_state
from monitoring.logger import MonitoringContext, MonitoringLogger
from monitoring.notifier import EventNotifier, NotificationEvent


def test_dashboard_state_roundtrip(tmp_path):
    p = tmp_path / "dash.json"
    state = RichDashboardState(regime="BULL", equity=123_456.0, positions=[{"symbol": "SPY"}])
    write_dashboard_state(str(p), state)
    loaded = read_dashboard_state(str(p))
    assert loaded.regime == "BULL"
    assert loaded.equity == 123_456.0
    assert loaded.positions[0]["symbol"] == "SPY"


def test_event_notifier_rate_limit(tmp_path):
    ml = MonitoringLogger(log_dir=str(tmp_path / "logs"))
    notifier = EventNotifier(monitoring_logger=ml, rate_limit_minutes=15)
    ctx = MonitoringContext(regime="BULL", probability=0.7, equity=100_000, positions=1, daily_pnl=100)
    event = NotificationEvent(event_type="data_feed_down", title="Data Feed", message="down")
    assert notifier.notify(event, ctx) is True
    assert notifier.notify(event, ctx) is False

