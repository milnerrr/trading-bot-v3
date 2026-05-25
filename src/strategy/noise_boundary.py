"""Noise-boundary signal calculation for SPY intraday momentum."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


LONG = "LONG"
SHORT = "SHORT"
NONE = "NONE"


@dataclass
class NoiseBoundaryCalculator:
    """Calculates daily noise boundaries and directional signals."""

    lookback_days: int = 14
    gap_adjustment_enabled: bool = True

    def calculate_boundaries(self, daily_bars: pd.DataFrame, today_open: float) -> dict[str, float]:
        """Return upper/lower boundaries from recent absolute close-to-close returns."""
        if daily_bars is None or daily_bars.empty:
            raise ValueError("daily_bars must contain at least two rows")
        if "close" not in daily_bars:
            raise ValueError("daily_bars must include a close column")
        if today_open <= 0:
            raise ValueError("today_open must be positive")

        closes = daily_bars["close"].astype(float).dropna()
        if len(closes) < 2:
            raise ValueError("daily_bars must contain at least two close values")

        returns = closes.pct_change().abs().dropna().tail(self.lookback_days)
        avg_daily_return = float(returns.mean()) if not returns.empty else 0.0
        if pd.isna(avg_daily_return):
            avg_daily_return = 0.0

        upper = float(today_open) * (1.0 + avg_daily_return)
        lower = float(today_open) * (1.0 - avg_daily_return)

        if self.gap_adjustment_enabled:
            yesterday_close = float(closes.iloc[-1])
            if yesterday_close > 0:
                gap_adjustment_factor = abs(float(today_open) / yesterday_close - 1.0)
                if today_open < yesterday_close:
                    upper *= 1.0 + gap_adjustment_factor
                elif today_open > yesterday_close:
                    lower *= 1.0 - gap_adjustment_factor

        return {"upper": upper, "lower": lower, "avg_daily_return": avg_daily_return}

    def check_signal(self, current_price: float, boundaries: dict[str, float]) -> str:
        """Return LONG, SHORT, or NONE for the current price versus the boundaries."""
        upper = float(boundaries["upper"])
        lower = float(boundaries["lower"])
        if current_price > upper:
            return LONG
        if current_price < lower:
            return SHORT
        return NONE

