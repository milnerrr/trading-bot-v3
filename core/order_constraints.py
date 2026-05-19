"""Shared crypto order sizing constraints."""

from __future__ import annotations

import math
from typing import Any, Tuple


DEFAULT_CRYPTO_MIN_INCREMENT = 1e-9


def round_crypto_qty(qty: float, precision: int = 9) -> float:
    """Floor-round quantity to exchange-supported precision."""
    qty_f = max(float(qty), 0.0)
    prec_i = max(int(precision), 0)
    factor = float(10**prec_i)
    return math.floor(qty_f * factor) / factor


def get_crypto_min_qty(symbol: str, price: float, cfg: Any) -> Tuple[float, float, float]:
    """Return (min_qty, min_notional_usd, min_trade_increment) for crypto symbol."""
    price_f = float(price)
    min_notional_usd = float(getattr(cfg.RISK, "crypto_min_notional_usd", 10.0))
    increments = getattr(cfg.RISK, "crypto_min_trade_increment_by_symbol", {}) or {}
    min_trade_increment = float(increments.get(str(symbol), DEFAULT_CRYPTO_MIN_INCREMENT))
    if price_f <= 0.0:
        return float("inf"), min_notional_usd, min_trade_increment
    min_notional_qty = min_notional_usd / price_f
    return max(min_notional_qty, min_trade_increment), min_notional_usd, min_trade_increment
