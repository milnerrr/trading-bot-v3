"""Session VWAP accumulator."""

from __future__ import annotations

from collections import deque
from typing import Any


class VWAPCalculator:
    """Maintains a rolling VWAP for the current intraday session."""

    def __init__(self) -> None:
        self.bars: deque[Any] = deque()
        self._price_volume_sum = 0.0
        self._volume_sum = 0.0

    def reset_session(self) -> None:
        """Clear all session state."""
        self.bars.clear()
        self._price_volume_sum = 0.0
        self._volume_sum = 0.0

    def update(self, bar: Any) -> float | None:
        """Add a one-minute bar and return the current VWAP."""
        high = float(getattr(bar, "high"))
        low = float(getattr(bar, "low"))
        close = float(getattr(bar, "close"))
        volume = float(getattr(bar, "volume", 0.0) or 0.0)

        self.bars.append(bar)
        if volume <= 0:
            return self.get_vwap()

        typical_price = (high + low + close) / 3.0
        self._price_volume_sum += typical_price * volume
        self._volume_sum += volume
        return self.get_vwap()

    def get_vwap(self) -> float | None:
        """Return current session VWAP, or None before any positive-volume bars."""
        if self._volume_sum <= 0:
            return None
        return self._price_volume_sum / self._volume_sum

