"""Portfolio and trade-level risk controls with circuit-breaker veto power."""

from __future__ import annotations

import copy
import logging
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import config
from core.order_constraints import get_crypto_min_qty, round_crypto_qty
from core.intraday_strategies.metadata import has_minimum_reward_after_fees
from notifier import Notifier

logger = logging.getLogger(__name__)

RISK_REJECT_FEE_EDGE = "fee_edge"
RISK_REJECT_POSITION_SIZE_ZERO = "position_size_zero"
RISK_REJECT_INVALID_STOP_LOSS = "invalid_stop_loss"
RISK_REJECT_INVALID_TAKE_PROFIT = "invalid_take_profit"
RISK_REJECT_TAKE_PROFIT_BELOW_FEE_FLOOR = "take_profit_below_fee_floor"
RISK_REJECT_DAILY_HALT = "daily_halt"
RISK_REJECT_MAX_DRAWDOWN_HALT = "max_drawdown_halt"
RISK_REJECT_EXPOSURE_LIMIT = "exposure_limit"
RISK_REJECT_TRADE_COUNT_LIMIT = "trade_count_limit"
RISK_REJECT_CONFIDENCE_TOO_LOW = "confidence_too_low"
RISK_REJECT_UNKNOWN = "unknown_risk_rejection"

REQUIRED_RISK_REJECTION_CODES = (
    RISK_REJECT_FEE_EDGE,
    RISK_REJECT_POSITION_SIZE_ZERO,
    RISK_REJECT_INVALID_STOP_LOSS,
    RISK_REJECT_INVALID_TAKE_PROFIT,
    RISK_REJECT_TAKE_PROFIT_BELOW_FEE_FLOOR,
    RISK_REJECT_DAILY_HALT,
    RISK_REJECT_MAX_DRAWDOWN_HALT,
    RISK_REJECT_EXPOSURE_LIMIT,
    RISK_REJECT_TRADE_COUNT_LIMIT,
    RISK_REJECT_CONFIDENCE_TOO_LOW,
    RISK_REJECT_UNKNOWN,
)


def _direction_str(signal_out: Any) -> str:
    raw = getattr(signal_out, "direction", "")
    if hasattr(raw, "value"):
        return str(getattr(raw, "value", raw)).upper()
    return str(raw or "").upper()


@dataclass
class PositionState:
    symbol: str
    market_value: float
    side: str = "long"
    sector: Optional[str] = None


@dataclass
class CircuitBreakerStatus:
    daily_reduce_active: bool = False
    daily_halt_active: bool = False
    weekly_reduce_active: bool = False
    weekly_halt_active: bool = False
    peak_halt_active: bool = False

    @property
    def any_active(self) -> bool:
        return (
            self.daily_reduce_active
            or self.daily_halt_active
            or self.weekly_reduce_active
            or self.weekly_halt_active
            or self.peak_halt_active
        )

    @property
    def halt_active(self) -> bool:
        return self.daily_halt_active or self.weekly_halt_active or self.peak_halt_active

    @property
    def reduce_active(self) -> bool:
        return self.daily_reduce_active or self.weekly_reduce_active


@dataclass
class PortfolioState:
    equity: float
    cash: float
    buying_power: float
    positions: List[PositionState] = field(default_factory=list)
    daily_pnl: float = 0.0
    weekly_pnl: float = 0.0
    peak_equity: float = 0.0
    drawdown: float = 0.0
    circuit_breaker_status: CircuitBreakerStatus = field(default_factory=CircuitBreakerStatus)
    flicker_change_count: int = 0
    flicker_rate: float = 0.0
    daily_trades_count: int = 0
    recent_signals: List[Dict[str, Any]] = field(default_factory=list)
    correlation_by_symbol: Dict[str, float] = field(default_factory=dict)


@dataclass
class RiskDecision:
    approved: bool
    modified_signal: Optional[Any]
    rejection_reason: Optional[str]
    rejection_code: Optional[str] = None
    rejection_details: Dict[str, Any] = field(default_factory=dict)
    modifications: List[str] = field(default_factory=list)


class CircuitBreaker:
    """Tracks drawdown-based kill switch tiers independently from signal generation."""

    def __init__(
        self,
        *,
        notifier: Optional[Notifier] = None,
        lock_file_path: str = "trading_halted.lock",
    ) -> None:
        self.notifier = notifier or Notifier()
        self.status = CircuitBreakerStatus()
        self.history: List[Dict[str, Any]] = []
        now = datetime.now(timezone.utc)
        self._day_start_equity: Optional[float] = None
        self._week_start_equity: Optional[float] = None
        self._day_marker = now.date()
        self._week_marker = (now.isocalendar().year, now.isocalendar().week)
        self._lock_file_path = Path(lock_file_path)

    def update(self, equity: float) -> None:
        """Capture daily/weekly anchor equity for drawdown calculations."""
        now = datetime.now(timezone.utc)
        day = now.date()
        week = (now.isocalendar().year, now.isocalendar().week)
        if self._day_start_equity is None or day != self._day_marker:
            self._day_marker = day
            self._day_start_equity = float(equity)
            self.status.daily_reduce_active = False
            self.status.daily_halt_active = False
        if self._week_start_equity is None or week != self._week_marker:
            self._week_marker = week
            self._week_start_equity = float(equity)
            self.status.weekly_reduce_active = False
            self.status.weekly_halt_active = False

    def reset_daily(self) -> None:
        self.status.daily_reduce_active = False
        self.status.daily_halt_active = False

    def reset_weekly(self) -> None:
        self.status.weekly_reduce_active = False
        self.status.weekly_halt_active = False

    def get_history(self) -> List[Dict[str, Any]]:
        return list(self.history)

    def check(self, portfolio_state: PortfolioState, hmm_regime: str = "unknown") -> CircuitBreakerStatus:
        self.update(portfolio_state.equity)
        equity = max(float(portfolio_state.equity), 1e-9)
        day_anchor = max(float(self._day_start_equity or equity), 1e-9)
        week_anchor = max(float(self._week_start_equity or equity), 1e-9)
        daily_dd = max((day_anchor - equity) / day_anchor, 0.0)
        weekly_dd = max((week_anchor - equity) / week_anchor, 0.0)
        peak_anchor = max(float(portfolio_state.peak_equity or equity), 1e-9)
        peak_dd = max((peak_anchor - equity) / peak_anchor, 0.0)
        open_positions = len(portfolio_state.positions)

        if peak_dd >= float(config.RISK.max_dd_from_peak) and not self.status.peak_halt_active:
            self.status.peak_halt_active = True
            self._write_lock_file()
            self._record_trigger(
                breaker_type="peak_dd_halt",
                actual_dd=peak_dd,
                equity=equity,
                positions_closed=open_positions,
                hmm_regime=hmm_regime,
                action="halt_all",
            )

        if weekly_dd >= float(config.RISK.weekly_dd_halt) and not self.status.weekly_halt_active:
            self.status.weekly_halt_active = True
            self._record_trigger(
                breaker_type="weekly_dd_halt",
                actual_dd=weekly_dd,
                equity=equity,
                positions_closed=open_positions,
                hmm_regime=hmm_regime,
                action="halt_rest_of_week",
            )
        elif weekly_dd >= float(config.RISK.weekly_dd_reduce) and not self.status.weekly_reduce_active:
            self.status.weekly_reduce_active = True
            self._record_trigger(
                breaker_type="weekly_dd_reduce",
                actual_dd=weekly_dd,
                equity=equity,
                positions_closed=0,
                hmm_regime=hmm_regime,
                action="reduce_size",
            )

        if daily_dd >= float(config.RISK.daily_dd_halt) and not self.status.daily_halt_active:
            self.status.daily_halt_active = True
            self._record_trigger(
                breaker_type="daily_dd_halt",
                actual_dd=daily_dd,
                equity=equity,
                positions_closed=open_positions,
                hmm_regime=hmm_regime,
                action="halt_rest_of_day",
            )
        elif daily_dd >= float(config.RISK.daily_dd_reduce) and not self.status.daily_reduce_active:
            self.status.daily_reduce_active = True
            self._record_trigger(
                breaker_type="daily_dd_reduce",
                actual_dd=daily_dd,
                equity=equity,
                positions_closed=0,
                hmm_regime=hmm_regime,
                action="reduce_size",
            )

        return self.status

    def _record_trigger(
        self,
        *,
        breaker_type: str,
        actual_dd: float,
        equity: float,
        positions_closed: int,
        hmm_regime: str,
        action: str,
    ) -> None:
        event = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "breaker_type": breaker_type,
            "actual_dd": actual_dd,
            "equity": equity,
            "positions_closed": positions_closed,
            "hmm_regime": hmm_regime,
            "action": action,
        }
        self.history.append(event)
        logger.warning("circuit_breaker_trigger=%s", event)
        self.notifier.notify_circuit_breaker(
            breaker_type=breaker_type,
            drawdown=actual_dd,
            equity=equity,
            positions_closed=positions_closed,
            hmm_regime=hmm_regime,
            action=action,
        )

    def _write_lock_file(self) -> None:
        try:
            self._lock_file_path.write_text(
                (
                    "Trading halted after peak drawdown breach.\n"
                    "Delete this file manually to allow trading to resume.\n"
                ),
                encoding="utf-8",
            )
        except Exception as exc:
            logger.error("failed to write trading halt lock file: %s", exc)


class RiskManager:
    """Hard risk gate with absolute veto over strategy/HMM signals."""

    def __init__(
        self,
        *,
        notifier: Optional[Notifier] = None,
        circuit_breaker: Optional[CircuitBreaker] = None,
    ) -> None:
        self.notifier = notifier or Notifier()
        self.circuit_breaker = circuit_breaker or CircuitBreaker(notifier=self.notifier)

    def validate_signal(self, signal: Any, portfolio_state: PortfolioState) -> RiskDecision:
        """Validate and potentially modify a signal before order submission."""
        signal_out = copy.deepcopy(signal)
        modifications: List[str] = []

        regime = str(getattr(signal_out, "regime_name", "unknown") or "unknown")
        cb_status = self.circuit_breaker.check(portfolio_state, hmm_regime=regime)
        portfolio_state.circuit_breaker_status = cb_status

        if cb_status.peak_halt_active:
            return self._reject(
                signal_out,
                "Peak drawdown halt active (manual lock required)",
                code=RISK_REJECT_MAX_DRAWDOWN_HALT,
            )
        if cb_status.halt_active:
            return self._reject(
                signal_out,
                "Circuit breaker halt active",
                code=RISK_REJECT_DAILY_HALT,
            )

        if _direction_str(signal_out) == "FLAT":
            return self._reject(signal_out, "Flat/No-trade signal", code=RISK_REJECT_UNKNOWN)

        if config.is_crypto_market() and _direction_str(signal_out) == "SHORT":
            return self._reject(
                signal_out,
                "Crypto long-only: short entries disabled",
                code=RISK_REJECT_UNKNOWN,
            )

        if getattr(signal_out, "stop_loss", None) in (None, 0):
            return self._reject(
                signal_out,
                "Missing stop loss (required)",
                code=RISK_REJECT_INVALID_STOP_LOSS,
            )

        if portfolio_state.daily_trades_count >= int(config.RISK.max_daily_trades):
            return self._reject(
                signal_out,
                "Max daily trades reached",
                code=RISK_REJECT_TRADE_COUNT_LIMIT,
            )
        if len(portfolio_state.positions) >= int(config.RISK.max_concurrent):
            return self._reject(
                signal_out,
                "Max concurrent positions reached",
                code=RISK_REJECT_TRADE_COUNT_LIMIT,
            )

        if not bool(self._signal_meta(signal_out, "is_tradeable", True)):
            return self._reject(signal_out, "Asset not tradeable", code=RISK_REJECT_UNKNOWN)

        spread_pct = self._spread_pct(signal_out)
        if spread_pct is not None and spread_pct > float(config.RISK.max_bid_ask_spread_pct):
            return self._reject(
                signal_out,
                f"Spread too wide ({spread_pct:.3%})",
                code=RISK_REJECT_UNKNOWN,
            )

        if self._is_duplicate(signal_out, portfolio_state):
            return self._reject(
                signal_out,
                "Duplicate signal within cool-off window",
                code=RISK_REJECT_TRADE_COUNT_LIMIT,
            )

        edge_reject, edge_reject_code = self._fee_edge_reject(signal_out)
        if edge_reject is not None:
            return self._reject(
                signal_out,
                edge_reject,
                code=edge_reject_code or RISK_REJECT_UNKNOWN,
            )

        entry = float(getattr(signal_out, "entry_price"))
        stop = float(getattr(signal_out, "stop_loss"))
        stop_distance = abs(entry - stop)
        if stop_distance <= 0.0:
            return self._reject(
                signal_out,
                "Invalid stop distance",
                code=RISK_REJECT_INVALID_STOP_LOSS,
            )

        equity = max(float(portfolio_state.equity), 1e-9)
        risk_budget = equity * float(config.RISK.max_risk_per_trade)
        shares_from_risk = risk_budget / stop_distance
        notional_from_risk = shares_from_risk * entry
        position_pct_from_risk = notional_from_risk / equity

        regime_cap = float(getattr(signal_out, "position_size_pct", config.RISK.max_single_position))
        capped_pct = min(position_pct_from_risk, regime_cap, float(config.RISK.max_single_position))
        if capped_pct < position_pct_from_risk:
            modifications.append("position_capped_by_regime_or_portfolio_limit")

        if bool(self._signal_meta(signal_out, "is_overnight", False)):
            gap_risk_budget = equity * float(config.RISK.overnight_gap_risk_cap)
            gap_shares = gap_risk_budget / (float(config.RISK.overnight_gap_risk_mult) * stop_distance)
            gap_notional_pct = (gap_shares * entry) / equity
            new_pct = min(capped_pct, gap_notional_pct)
            if new_pct < capped_pct:
                capped_pct = new_pct
                modifications.append("overnight_gap_risk_cap_applied")

        corr = self._resolve_correlation(signal_out, portfolio_state)
        if corr is not None:
            if corr > float(config.RISK.correlation_reject):
                return self._reject(
                    signal_out,
                    f"Correlation too high ({corr:.2f})",
                    code=RISK_REJECT_EXPOSURE_LIMIT,
                )
            if corr > float(config.RISK.correlation_reduce):
                capped_pct *= float(config.RISK.correlation_size_reduction_mult)
                modifications.append("size_reduced_for_correlation")

        if cb_status.reduce_active:
            capped_pct *= 0.5
            modifications.append("size_reduced_by_circuit_breaker")

        notional = capped_pct * equity
        if notional < float(config.RISK.min_position_usd):
            return self._reject(
                signal_out,
                f"Position below minimum ${float(config.RISK.min_position_usd):.2f}",
                code=RISK_REJECT_POSITION_SIZE_ZERO,
            )

        if notional > float(portfolio_state.buying_power):
            return self._reject(
                signal_out,
                "Insufficient buying power",
                code=RISK_REJECT_EXPOSURE_LIMIT,
            )

        existing_exposure = self._current_total_exposure(portfolio_state.positions, equity)
        post_exposure = existing_exposure + capped_pct
        if post_exposure > float(config.RISK.max_exposure):
            return self._reject(
                signal_out,
                "Portfolio max exposure breached",
                code=RISK_REJECT_EXPOSURE_LIMIT,
            )
        if (1.0 - post_exposure) < float(config.RISK.min_cash_buffer):
            return self._reject(
                signal_out,
                "Minimum cash buffer breached",
                code=RISK_REJECT_EXPOSURE_LIMIT,
            )

        if not self._sector_exposure_ok(signal_out, portfolio_state, capped_pct, equity):
            return self._reject(
                signal_out,
                "Sector exposure limit breached",
                code=RISK_REJECT_EXPOSURE_LIMIT,
            )

        leverage = self._decide_leverage(signal_out, portfolio_state, cb_status)
        if leverage != float(getattr(signal_out, "leverage", config.RISK.default_leverage)):
            modifications.append(f"leverage_forced_to_{leverage:.2f}x")
        if leverage > float(config.RISK.max_leverage):
            return self._reject(
                signal_out,
                "Leverage exceeds max",
                code=RISK_REJECT_EXPOSURE_LIMIT,
            )

        post_notional = self._total_notional(portfolio_state.positions) + notional
        if (post_notional / equity) > float(config.RISK.max_leverage):
            return self._reject(
                signal_out,
                "Portfolio leverage limit breached",
                code=RISK_REJECT_EXPOSURE_LIMIT,
            )

        setattr(signal_out, "position_size_pct", capped_pct)
        setattr(signal_out, "leverage", leverage)

        # --- P0-1: stamp qty / notional onto the approved signal -------------
        # Live executor (BrokerOrderExecutor) requires qty (or notional). Without this
        # step every approved signal raises ValueError downstream.
        target_notional = capped_pct * leverage * equity
        qty_target = target_notional / entry if entry > 0 else 0.0
        fractional = bool(getattr(config.RISK, "fractional_shares", True))
        sizing_details: Dict[str, Any] = {
            "proposed_notional": float(target_notional),
            "raw_qty": float(qty_target),
        }
        min_qty = float(getattr(config.RISK, "fractional_min_qty", 0.0))
        if fractional:
            if config.is_crypto_market():
                min_qty, min_notional_usd, min_trade_increment = get_crypto_min_qty(
                    str(getattr(signal_out, "symbol", "")),
                    float(entry),
                    config,
                )
                qty_precision = int(getattr(config.RISK, "crypto_qty_precision", 9))
                rounded_qty = round_crypto_qty(qty_target, qty_precision)
                sizing_details.update(
                    {
                        "rounded_qty": float(rounded_qty),
                        "min_qty": float(min_qty),
                        "crypto_min_notional_usd": float(min_notional_usd),
                        "min_trade_increment": float(min_trade_increment),
                    }
                )
                if float(target_notional) < float(min_notional_usd):
                    return self._reject(
                        signal_out,
                        (
                            "Proposed notional below crypto minimum "
                            f"(${float(target_notional):.2f} < ${float(min_notional_usd):.2f})"
                        ),
                        code=RISK_REJECT_POSITION_SIZE_ZERO,
                        details=sizing_details,
                    )
                if rounded_qty <= 0.0:
                    return self._reject(
                        signal_out,
                        "Quantity rounded to zero after precision",
                        code=RISK_REJECT_POSITION_SIZE_ZERO,
                        details=sizing_details,
                    )
                if rounded_qty < min_qty:
                    return self._reject(
                        signal_out,
                        (
                            "Position below crypto min quantity "
                            f"(qty {rounded_qty:.9f} < min_qty {min_qty:.9f})"
                        ),
                        code=RISK_REJECT_POSITION_SIZE_ZERO,
                        details=sizing_details,
                    )
                final_qty = float(rounded_qty)
            else:
                final_qty = float(qty_target)
                sizing_details.update(
                    {
                        "rounded_qty": float(final_qty),
                        "min_qty": float(min_qty),
                    }
                )
                if final_qty < min_qty:
                    return self._reject(
                        signal_out,
                        f"Position below fractional dust floor ({final_qty:.6f} < {min_qty})",
                        code=RISK_REJECT_POSITION_SIZE_ZERO,
                        details=sizing_details,
                    )
        else:
            final_qty = float(int(qty_target))
            sizing_details.update(
                {
                    "rounded_qty": float(final_qty),
                    "min_qty": 1.0,
                }
            )
            if final_qty <= 0.0:
                return self._reject(
                    signal_out,
                    f"Whole-share intent rounds to zero (target={qty_target:.4f})",
                    code=RISK_REJECT_POSITION_SIZE_ZERO,
                    details=sizing_details,
                )
        final_notional = final_qty * entry
        sizing_details["final_notional"] = float(final_notional)
        if final_notional < float(config.RISK.min_position_usd):
            return self._reject(
                signal_out,
                f"Position below minimum ${float(config.RISK.min_position_usd):.2f}",
                code=RISK_REJECT_POSITION_SIZE_ZERO,
                details=sizing_details,
            )
        setattr(signal_out, "qty", final_qty)
        setattr(signal_out, "notional", final_notional)
        setattr(signal_out, "fractional", fractional and final_qty != float(int(final_qty)))
        if not fractional:
            modifications.append("whole_share_rounded")

        return RiskDecision(
            approved=True,
            modified_signal=signal_out,
            rejection_reason=None,
            rejection_code=None,
            modifications=modifications,
        )

    def _reject(
        self,
        signal_out: Any,
        reason: str,
        *,
        code: str = RISK_REJECT_UNKNOWN,
        details: Optional[Dict[str, Any]] = None,
    ) -> RiskDecision:
        code_out = str(code or RISK_REJECT_UNKNOWN)
        logger.warning(
            "risk_reject symbol=%s reason=%s code=%s",
            getattr(signal_out, "symbol", "unknown"),
            reason,
            code_out,
            extra={"risk_rejection_reason": reason, "risk_rejection_code": code_out},
        )
        return RiskDecision(
            approved=False,
            modified_signal=signal_out,
            rejection_reason=reason,
            rejection_code=code_out,
            rejection_details=dict(details or {}),
            modifications=[],
        )

    def _signal_meta(self, signal_out: Any, key: str, default: Any) -> Any:
        meta = getattr(signal_out, "metadata", {}) or {}
        if not isinstance(meta, dict):
            return default
        return meta.get(key, default)

    def _fee_edge_reject(self, signal_out: Any) -> tuple[Optional[str], Optional[str]]:
        """Reject when expected gross edge does not clear round-trip fees × multiplier."""
        meta = getattr(signal_out, "metadata", {}) or {}
        if not isinstance(meta, dict):
            return None, None
        edge = meta.get("expected_edge_pct")
        fee_rt = meta.get("estimated_round_trip_fee_pct")
        if edge is None or fee_rt is None:
            return None, None
        try:
            edge_f = float(edge)
            fee_f = float(fee_rt)
        except (TypeError, ValueError):
            return None, None
        mult = float(getattr(config.RISK, "min_expected_edge_vs_fees", 1.5))
        if edge_f < fee_f * mult:
            return (
                f"fee_edge: expected edge {edge_f:.4%} below minimum "
                f"{fee_f * mult:.4%} (fees×{mult:g})",
                RISK_REJECT_FEE_EDGE,
            )
        entry = getattr(signal_out, "entry_price", None)
        tp = getattr(signal_out, "take_profit", None)
        if entry is not None and tp is not None and not has_minimum_reward_after_fees(entry, tp, fee_f, mult):
            try:
                edge_from_tp = abs(float(tp) - float(entry)) / max(float(entry), 1e-9)
            except (TypeError, ValueError):
                edge_from_tp = 0.0
            return (
                f"fee_edge: take-profit edge {edge_from_tp:.4%} below minimum "
                f"{fee_f * mult:.4%} (fees×{mult:g})",
                RISK_REJECT_TAKE_PROFIT_BELOW_FEE_FLOOR,
            )
        return None, None

    def _spread_pct(self, signal_out: Any) -> Optional[float]:
        spread = self._signal_meta(signal_out, "bid_ask_spread_pct", None)
        if spread is not None:
            return float(spread)
        bid = self._signal_meta(signal_out, "bid", None)
        ask = self._signal_meta(signal_out, "ask", None)
        if bid is None or ask is None:
            return None
        mid = (float(bid) + float(ask)) / 2.0
        if mid <= 0:
            return None
        return (float(ask) - float(bid)) / mid

    def _is_duplicate(self, signal_out: Any, portfolio_state: PortfolioState) -> bool:
        symbol = str(getattr(signal_out, "symbol", ""))
        direction = _direction_str(signal_out)
        now = datetime.now(timezone.utc)
        window = timedelta(seconds=int(config.RISK.duplicate_signal_window_seconds))
        for item in portfolio_state.recent_signals:
            if item.get("symbol") != symbol:
                continue
            if item.get("direction") != direction:
                continue
            ts = item.get("timestamp")
            if isinstance(ts, datetime):
                ts_dt = ts if ts.tzinfo is not None else ts.replace(tzinfo=timezone.utc)
            elif isinstance(ts, str):
                try:
                    ts_dt = datetime.fromisoformat(ts.replace("Z", "+00:00"))
                except ValueError:
                    continue
            else:
                continue
            if now - ts_dt <= window:
                return True
        return False

    def _resolve_correlation(self, signal_out: Any, portfolio_state: PortfolioState) -> Optional[float]:
        sig_corr = self._signal_meta(signal_out, "rolling_correlation_60d", None)
        if sig_corr is not None:
            return float(sig_corr)
        symbol = str(getattr(signal_out, "symbol", ""))
        state_corr = portfolio_state.correlation_by_symbol.get(symbol)
        if state_corr is not None:
            return float(state_corr)
        return None

    def _current_total_exposure(self, positions: List[PositionState], equity: float) -> float:
        if equity <= 0:
            return 0.0
        return self._total_notional(positions) / equity

    def _total_notional(self, positions: List[PositionState]) -> float:
        return sum(abs(float(p.market_value)) for p in positions)

    def _sector_exposure_ok(
        self,
        signal_out: Any,
        portfolio_state: PortfolioState,
        new_position_pct: float,
        equity: float,
    ) -> bool:
        if equity <= 0:
            return False
        target_sector = self._signal_meta(signal_out, "sector", None)
        if not target_sector:
            return True
        sector_notional = 0.0
        for p in portfolio_state.positions:
            if p.sector == target_sector:
                sector_notional += abs(float(p.market_value))
        sector_notional += new_position_pct * equity
        return (sector_notional / equity) <= float(config.RISK.max_sector_exposure)

    def _decide_leverage(
        self,
        signal_out: Any,
        portfolio_state: PortfolioState,
        cb_status: CircuitBreakerStatus,
    ) -> float:
        forced = False
        uncertainty = bool(self._signal_meta(signal_out, "uncertainty_mode", False))
        if getattr(signal_out, "regime_probability", 1.0) < float(config.HMM.min_confidence):
            uncertainty = True
        if uncertainty:
            forced = True
        if cb_status.any_active:
            forced = True
        if len(portfolio_state.positions) >= 3:
            forced = True
        if int(portfolio_state.flicker_change_count) >= int(config.HMM.flicker_threshold):
            forced = True
        if forced:
            return float(config.RISK.default_leverage)

        regime_name = str(getattr(signal_out, "regime_name", "")).lower()
        low_vol_regime = "low" in regime_name or "calm" in regime_name
        if not low_vol_regime:
            bucket = str(self._signal_meta(signal_out, "bucket", "")).lower()
            low_vol_regime = bucket == "low_vol"

        if low_vol_regime:
            return min(
                float(getattr(signal_out, "leverage", config.RISK.max_leverage)),
                float(config.RISK.max_leverage),
            )
        return float(config.RISK.default_leverage)
