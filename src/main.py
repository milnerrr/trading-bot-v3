"""Runtime orchestrator for the SPY Noise-Boundary Intraday Momentum bot."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import signal
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

from src.broker.alpaca_client import AlpacaClient
from src.broker.order_manager import OrderManager
from src.data.market_data import MarketDataService
from src.data.vix_data import VIXDataClient
from src.execution.executor import Executor
from src.risk.risk_manager import RiskManager
from src.strategy.noise_boundary import NoiseBoundaryCalculator
from src.strategy.signal_engine import SignalEngine, vix_regime
from src.strategy.vwap import VWAPCalculator
from src.utils.logger import setup_logger
from src.utils.market_hours import is_signal_check_time, minutes_to_close, to_et
from src.utils.notifier import DiscordNotifier


CONFIG_PATH = Path("config/strategy_config.json")


@dataclass
class RuntimeState:
    boundaries: dict[str, float] | None = None
    latest_price: float | None = None
    latest_vix: float | None = None
    daily_vol: float = 0.01


def load_config(path: Path = CONFIG_PATH) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


async def run_bot(dry_run: bool = False) -> None:
    load_dotenv()
    config = load_config()
    logger = setup_logger()
    notifier = DiscordNotifier(
        os.getenv("DISCORD_WEBHOOK_URL", ""),
        enabled=os.getenv("DISCORD_WEBHOOK_ENABLED", "true").lower() == "true",
    )

    alpaca_client = AlpacaClient(data_feed=config.get("data_feed", "sip"))
    order_manager = OrderManager(alpaca_client.trading_client)
    risk_manager = RiskManager(config, alpaca_client, order_manager, notifier)
    noise_calculator = NoiseBoundaryCalculator(
        lookback_days=config["noise_boundary"]["lookback_days"],
        legacy_gap_adjustment=config["noise_boundary"].get("legacy_gap_adjustment", False),
        use_absolute_returns=config["noise_boundary"].get("use_absolute_returns", True),
    )
    vwap_calculator = VWAPCalculator()
    executor = Executor(alpaca_client, order_manager, risk_manager, config, notifier)
    signal_engine = SignalEngine(noise_calculator, vwap_calculator, risk_manager, executor, config, notifier)
    market_data = MarketDataService(alpaca_client)
    vix_client = VIXDataClient()
    state = RuntimeState()
    symbol = config["symbol"]

    logger.info("Starting SPY bot in %s mode", "paper" if alpaca_client.paper else "live")
    logger.info("Account equity %.2f, buying_power %.2f", alpaca_client.get_equity(), alpaca_client.get_buying_power())
    risk_manager.initialise_session()
    await prepare_session(symbol, market_data, noise_calculator, vix_client, state, notifier, alpaca_client, logger)

    runtime = {
        "config": config,
        "logger": logger,
        "symbol": symbol,
        "state": state,
        "market_data": market_data,
        "vwap_calculator": vwap_calculator,
        "signal_engine": signal_engine,
        "executor": executor,
        "alpaca_client": alpaca_client,
        "risk_manager": risk_manager,
        "notifier": notifier,
        "vix_client": vix_client,
        "noise_calculator": noise_calculator,
        "order_manager": order_manager,
    }
    alpaca_client.subscribe_trade_updates(executor.on_trade_update)
    async def callback(bar: Any) -> None:
        await handle_bar(bar, runtime)
    market_data.subscribe_minute_bars(symbol, callback)

    stop_event = asyncio.Event()

    def _request_shutdown() -> None:
        stop_event.set()

    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        loop.add_signal_handler(sig, _request_shutdown)

    tasks = [
        asyncio.create_task(signal_checker(runtime, stop_event)),
        asyncio.create_task(eod_flattener(runtime, stop_event)),
        asyncio.create_task(session_initialiser(runtime, stop_event)),
    ]
    if not dry_run:
        tasks.append(asyncio.create_task(asyncio.to_thread(alpaca_client.run_data_stream)))
        tasks.append(asyncio.create_task(asyncio.to_thread(alpaca_client.run_trading_stream)))
    runtime["tasks"] = tasks

    await stop_event.wait()
    runtime["alpaca_client"].stop_streams()
    for task in tasks:
        task.cancel()
    await shutdown(runtime)


async def prepare_session(
    symbol: str,
    market_data: MarketDataService,
    noise_calculator: NoiseBoundaryCalculator,
    vix_client: VIXDataClient,
    state: RuntimeState,
    notifier: DiscordNotifier,
    alpaca_client: AlpacaClient,
    logger: Any,
) -> None:
    daily_bars = market_data.get_historical_daily_bars(symbol, noise_calculator.lookback_days)
    today_open = float(daily_bars["open"].iloc[-1]) if "open" in daily_bars else float(daily_bars["close"].iloc[-1])
    state.boundaries = noise_calculator.calculate_boundaries(daily_bars, today_open)
    state.daily_vol = max(float(state.boundaries["avg_daily_return"]), 0.0001)
    state.latest_vix = vix_client.get_vix_spot()
    regime = vix_regime(state.latest_vix)
    logger.info(
        "Session ready. Upper: %.2f, Lower: %.2f, VIX: %s, Regime: %s",
        state.boundaries["upper"],
        state.boundaries["lower"],
        "UNKNOWN" if state.latest_vix is None else f"{state.latest_vix:.1f}",
        regime,
    )
    await notifier.session_start(
        alpaca_client.get_equity(),
        alpaca_client.get_buying_power(),
        state.boundaries["upper"],
        state.boundaries["lower"],
        state.latest_vix or 0.0,
        regime,
    )


async def handle_bar(bar: Any, runtime: dict[str, Any]) -> None:
    runtime["market_data"].record_session_bar(bar)
    runtime["vwap_calculator"].update(bar)
    close = float(getattr(bar, "close"))
    runtime["state"].latest_price = close
    risk_manager = runtime["risk_manager"]
    if risk_manager.current_position_entry_price is not None:
        risk_manager.update_unrealized(close)
        hard_stopped, _ = risk_manager.check_hard_stop(close)
        if hard_stopped:
            return
        daily_loss_tripped, _ = risk_manager.check_daily_loss_intraday()
        if daily_loss_tripped:
            return
    position = runtime["alpaca_client"].get_position(runtime["symbol"])
    boundaries = runtime["state"].boundaries
    if boundaries is None:
        return
    bar_time = to_et(getattr(bar, "timestamp", None)) if getattr(bar, "timestamp", None) is not None else to_et()
    should_exit, reason, _ = runtime["signal_engine"].evaluate_exit_signal(
        close,
        position,
        boundaries,
        runtime["vwap_calculator"].get_vwap(),
        current_time=bar_time,
    )
    if should_exit and position is not None:
        qty = abs(int(float(getattr(position, "qty", 0))))
        entry_price = float(getattr(position, "avg_entry_price", close))
        side = getattr(position, "side", "long")
        runtime["executor"].handle_exit_signal(runtime["symbol"], side, entry_price, close, qty, reason)


async def signal_checker(runtime: dict[str, Any], stop_event: asyncio.Event) -> None:
    while not stop_event.is_set():
        now = to_et()
        state = runtime["state"]
        if is_signal_check_time(now) and state.latest_price is not None and state.boundaries is not None:
            position = runtime["alpaca_client"].get_position(runtime["symbol"])
            signal_value = runtime["signal_engine"].evaluate_entry_signal(
                state.latest_price,
                now,
                state.boundaries,
                position,
                state.latest_vix,
            )
            runtime["executor"].execute_signal(
                signal_value,
                runtime["symbol"],
                state.latest_price,
                state.daily_vol,
                state.latest_vix or 0.0,
                state.boundaries["avg_daily_return"],
            )
        await asyncio.sleep(30)


async def eod_flattener(runtime: dict[str, Any], stop_event: asyncio.Event) -> None:
    while not stop_event.is_set():
        if 0 <= minutes_to_close() <= runtime["config"]["execution"].get("flat_before_close_minutes", 5):
            runtime["executor"].flatten_eod()
            summary = runtime["risk_manager"].get_session_summary()
            await runtime["notifier"].session_end(
                summary["session_pnl"],
                summary["trade_count"],
                0,
                0,
                runtime["alpaca_client"].get_equity(),
            )
            await asyncio.sleep(3600)
        await asyncio.sleep(30)


async def session_initialiser(runtime: dict[str, Any], stop_event: asyncio.Event) -> None:
    last_session_date = None
    while not stop_event.is_set():
        now = to_et()
        if now.hour == 9 and now.minute == 30 and last_session_date != now.date():
            runtime["vwap_calculator"].reset_session()
            runtime["risk_manager"].initialise_session()
            await prepare_session(
                runtime["symbol"],
                runtime["market_data"],
                runtime["noise_calculator"],
                runtime["vix_client"],
                runtime["state"],
                runtime["notifier"],
                runtime["alpaca_client"],
                runtime["logger"],
            )
            last_session_date = now.date()
        await asyncio.sleep(30)


async def shutdown(runtime: dict[str, Any]) -> None:
    runtime["logger"].info("Shutdown requested; cancelling orders and closing positions")
    runtime["order_manager"].cancel_all_orders()
    runtime["executor"].flatten_eod()
    summary = runtime["risk_manager"].get_session_summary()
    await runtime["notifier"].session_end(
        summary["session_pnl"],
        summary["trade_count"],
        0,
        0,
        runtime["alpaca_client"].get_equity(),
    )


def cli() -> None:
    parser = argparse.ArgumentParser(description="SPY Noise-Boundary Intraday Momentum bot")
    parser.add_argument("--dry-run", action="store_true", help="Initialise components without starting Alpaca streams")
    args = parser.parse_args()
    asyncio.run(run_bot(dry_run=args.dry_run))


if __name__ == "__main__":
    cli()
