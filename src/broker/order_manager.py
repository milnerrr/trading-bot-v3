"""Order placement helpers for alpaca-py."""

from __future__ import annotations

from typing import Any

try:  # pragma: no cover - exercised by integration runtime
    from alpaca.trading.enums import OrderSide, OrderType, QueryOrderStatus, TimeInForce
    from alpaca.trading.requests import (
        ClosePositionRequest,
        GetOrdersRequest,
        LimitOrderRequest,
        MarketOrderRequest,
        StopLossRequest,
        TakeProfitRequest,
        TrailingStopOrderRequest,
    )
except ImportError:  # pragma: no cover
    OrderSide = OrderType = QueryOrderStatus = TimeInForce = None
    ClosePositionRequest = GetOrdersRequest = LimitOrderRequest = None
    MarketOrderRequest = StopLossRequest = TakeProfitRequest = TrailingStopOrderRequest = None


class OrderManager:
    """Small order-management facade over TradingClient."""

    def __init__(self, trading_client: Any) -> None:
        self.trading_client = trading_client

    def submit_market_order(self, symbol: str, qty: int, side: str) -> Any:
        request = MarketOrderRequest(
            symbol=symbol,
            qty=qty,
            side=self._side(side),
            time_in_force=TimeInForce.DAY,
        )
        return self.trading_client.submit_order(request)

    def submit_bracket_order(
        self,
        symbol: str,
        qty: int,
        side: str,
        stop_loss_price: float,
        take_profit_price: float,
    ) -> Any:
        request = MarketOrderRequest(
            symbol=symbol,
            qty=qty,
            side=self._side(side),
            time_in_force=TimeInForce.DAY,
            order_class="bracket",
            stop_loss=StopLossRequest(stop_price=stop_loss_price),
            take_profit=TakeProfitRequest(limit_price=take_profit_price),
        )
        return self.trading_client.submit_order(request)

    def submit_trailing_stop_order(self, symbol: str, qty: int, side: str, trail_percent: float) -> Any:
        request = TrailingStopOrderRequest(
            symbol=symbol,
            qty=qty,
            side=self._side(side),
            time_in_force=TimeInForce.DAY,
            trail_percent=trail_percent,
        )
        return self.trading_client.submit_order(request)

    def submit_limit_order(self, symbol: str, qty: int, side: str, limit_price: float) -> Any:
        request = LimitOrderRequest(
            symbol=symbol,
            qty=qty,
            side=self._side(side),
            time_in_force=TimeInForce.DAY,
            limit_price=limit_price,
        )
        return self.trading_client.submit_order(request)

    def cancel_all_orders(self) -> Any:
        return self.trading_client.cancel_orders()

    def close_all_positions(self) -> Any:
        return self.trading_client.close_all_positions(cancel_orders=True)

    def close_position(self, symbol: str) -> Any:
        try:
            return self.trading_client.close_position(symbol, ClosePositionRequest())
        except TypeError:
            return self.trading_client.close_position(symbol)

    def get_open_orders(self) -> list[Any]:
        request = GetOrdersRequest(status=QueryOrderStatus.OPEN)
        return list(self.trading_client.get_orders(filter=request))

    @staticmethod
    def _side(side: str) -> Any:
        side_lower = side.lower()
        if OrderSide is None:
            return side_lower
        return OrderSide.BUY if side_lower in {"buy", "long"} else OrderSide.SELL

