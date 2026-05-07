"""
HyperQuant — Institutional-Grade Hyperliquid Perpetual Futures Trading Bot
==========================================================================
Main entry point. Orchestrates strategy execution, risk management,
data feeds, and order management.

DISCLAIMER: Trading on Hyperliquid involves high risk of total capital loss
due to leverage. This is not financial advice. Use at your own risk.
"""

import asyncio
import signal
import sys
import json
import argparse
from pathlib import Path
from datetime import datetime, timezone

import pandas as pd
import structlog
from apscheduler.schedulers.asyncio import AsyncIOScheduler

from config import get_config
from utils.logger import setup_logging
from utils.exchange_client import ExchangeClient
from utils.telegram_notifier import TelegramNotifier
from utils.data_feed import DataFeed
from strategies.strategy_master import MasterStrategy
from risk.risk_manager import RiskManager

log = structlog.get_logger()


class TradingBot:
    """
    Core trading bot orchestrator.

    Lifecycle:
    1. Initialize exchange, validate symbols, set up strategies
    2. Cancel stale orders and reconcile TP tracker with live positions
    3. Run trading cycle on each candle close
    4. Execute signals through risk manager -> order manager
    5. Monitor positions, manage stops/TPs
    6. Graceful shutdown on Ctrl+C
    """

    def __init__(self, config: dict):
        self.config = config
        self.running = False
        self.start_time = datetime.now(timezone.utc)

        # Core components
        self.exchange: ExchangeClient | None = None
        self.data_feed: DataFeed | None = None
        self.risk_manager: RiskManager | None = None
        self.master_strategy: MasterStrategy | None = None
        self.notifier: TelegramNotifier | None = None
        self.scheduler: AsyncIOScheduler | None = None

        # Trade log file
        self.trades_file = Path("logs/trades.json")
        self.trades_file.parent.mkdir(parents=True, exist_ok=True)

    async def initialize(self) -> None:
        """Initialize all bot components with symbol validation."""
        log.info("bot.initializing", mode=self.config["general"]["mode"],
                 network=self.config["general"]["network"])

        # Exchange client
        self.exchange = ExchangeClient(self.config)
        await self.exchange.connect()

        # Symbol validation
        original_symbols = self.config["symbols"]["active"]
        valid_symbols = self.exchange.validate_symbols(original_symbols)

        if not valid_symbols:
            raise ValueError("No valid symbols found! Check your config against the exchange.")

        self.config["symbols"]["active"] = valid_symbols
        log.info("bot.symbols_validated",
                 original=len(original_symbols),
                 valid=len(valid_symbols),
                 symbols=valid_symbols)

        # Data feed (on-demand, no background polling)
        self.data_feed = DataFeed(self.exchange, self.config)

        # Risk manager
        self.risk_manager = RiskManager(self.config, self.exchange)

        # Master strategy
        self.master_strategy = MasterStrategy(self.config, self.exchange, self.risk_manager)

        # Telegram notifier with interactive commands
        if self.config["telegram"]["enabled"]:
            self.notifier = TelegramNotifier(self.config)
            self.notifier.set_bot_reference(self)
            self.risk_manager.set_notifier(self.notifier)

        # Scheduler
        self.scheduler = AsyncIOScheduler(timezone="UTC")
        self._setup_scheduled_tasks()

        log.info("bot.initialized", symbols=self.config["symbols"]["active"],
                 mode=self.config["general"]["mode"])

    def _setup_scheduled_tasks(self) -> None:
        """Configure periodic tasks."""
        self.scheduler.add_job(
            self._check_funding_rates, "interval", minutes=30, id="funding_check"
        )
        self.scheduler.add_job(
            self._daily_summary, "cron", hour=0, minute=5, id="daily_summary"
        )
        self.scheduler.add_job(
            self._health_check, "interval", seconds=120, id="health_check"
        )
        self.scheduler.add_job(
            self._recalculate_risk, "interval", minutes=10, id="risk_recalc"
        )

    async def _startup_cleanup(self) -> None:
        """
        On startup: cancel ALL stale orders and reconcile TP tracker.
        This prevents ghost orders from previous runs (especially wrongly-placed TPs).
        """
        log.info("bot.startup_cleanup")

        # 1. Cancel all existing open orders (they may be stale/wrong from before fix)
        try:
            cancelled = await self.exchange.cancel_all_orders()
            log.info("bot.stale_orders_cancelled", count=cancelled)
            if self.notifier and cancelled > 0:
                await self.notifier.send(
                    f"🧹 Startup cleanup: cancelled {cancelled} stale orders.\n"
                    f"Fresh TP/SL orders will be placed with correct triggers."
                )
        except Exception as e:
            log.error("bot.cleanup_cancel_error", error=str(e)[:100])

        # 2. Get current positions and reconcile TP tracker
        try:
            positions = await self.exchange.get_positions()
            open_symbols = {p["symbol"] for p in positions}

            # Remove TP tracker entries for positions that no longer exist
            stale_tp = [s for s in self.risk_manager._tp_tracker if s not in open_symbols]
            for s in stale_tp:
                self.risk_manager.clear_tp_tracker(s)
                self.risk_manager.clear_trailing_stop(s)
                log.info("bot.cleared_stale_tp_tracker", symbol=s)

            # For existing positions, re-place SL/TP orders on the exchange
            for pos in positions:
                if pos["size"] == 0:
                    continue
                await self._replplace_sl_tp_for_position(pos)

            log.info("bot.startup_reconciliation_complete",
                     positions=len(positions),
                     tp_tracked=len(self.risk_manager._tp_tracker))

        except Exception as e:
            log.error("bot.reconciliation_error", error=str(e)[:100])

    async def _replplace_sl_tp_for_position(self, pos: dict) -> None:
        """Re-place SL and TP orders for an existing position after startup cleanup."""
        symbol = pos["symbol"]
        side = pos["side"]
        size = pos["size"]
        entry = pos["entry_price"]

        atr_value = self.risk_manager._atr_cache.get(symbol)
        if not atr_value:
            # Estimate ATR from entry price if cache is empty
            atr_value = entry * 0.01  # 1% fallback

        sl_config = self.config["risk"]["stop_loss"]

        # Check if we have trailing stop data from persistence
        ts = self.risk_manager._trailing_stops.get(symbol)
        if ts:
            # Use persisted trailing stop level
            stop_price = ts["current_stop"]
        else:
            # Calculate fresh SL from config
            sl_distance = atr_value * sl_config["atr_multiplier"]
            if side == "long":
                stop_price = entry - sl_distance
            else:
                stop_price = entry + sl_distance

        # Place SL on exchange
        sl_side = "sell" if side == "long" else "buy"
        sl_order = await self.exchange.place_stop_order(
            symbol=symbol, side=sl_side, size=size, stop_price=stop_price
        )
        if sl_order:
            self.risk_manager.register_order_ids(symbol, sl_order_id=sl_order.get("id"))
            log.info("bot.sl_replaced", symbol=symbol, price=f"${stop_price:.4f}")

        # Re-place TP orders if we have tracker data
        tp_data = self.risk_manager._tp_tracker.get(symbol)
        if tp_data:
            tp_side = "sell" if side == "long" else "buy"
            tp_order_ids = []
            for level in tp_data["levels"]:
                if level["filled"]:
                    continue
                tp_size = level["size"]
                tp_size = min(tp_size, tp_data["remaining_size"])
                if tp_size <= 0:
                    continue
                tp_order = await self.exchange.place_tp_order(
                    symbol=symbol, side=tp_side, size=tp_size, tp_price=level["price"]
                )
                if tp_order:
                    tp_order_ids.append(tp_order.get("id"))
                await asyncio.sleep(0.3)

            if tp_order_ids:
                self.risk_manager.register_order_ids(symbol, tp_order_ids=tp_order_ids)
                log.info("bot.tp_replaced", symbol=symbol, count=len(tp_order_ids))

    async def run(self) -> None:
        """Main bot loop."""
        await self.initialize()
        self.running = True
        self.scheduler.start()

        mode = self.config["general"]["mode"]
        if mode == "backtest":
            log.info("bot.mode.backtest")
            await self._run_backtest()
            return

        log.info("bot.starting", mode=mode)

        # Show balance on start
        balance = await self.exchange.get_balance()
        start_msg = (
            f"🚀 <b>HyperQuant Started</b>\n"
            f"Mode: <b>{mode}</b> | Network: <b>{self.config['general']['network']}</b>\n"
            f"Balance: <b>${balance:.2f} USDC</b>\n"
            f"Symbols: {len(self.config['symbols']['active'])}\n"
            f"Risk/trade: {self.config['risk']['max_risk_per_trade_pct']}% | Leverage: {self.config['risk']['leverage']['default']}x"
        )
        log.info("bot.balance", balance=f"${balance:.2f}")
        if self.notifier:
            await self.notifier.send(start_msg)

        try:
            # Start Telegram command polling
            if self.notifier:
                await self.notifier.start_command_polling()

            # Initialize data feeds
            await self.data_feed.subscribe_all(self.config["symbols"]["active"])

            # Cancel stale orders and reconcile state
            await self._startup_cleanup()

            cycle_count = 0
            while self.running:
                try:
                    cycle_count += 1
                    log.info("bot.cycle_start", cycle=cycle_count)
                    await self._trading_cycle()
                    log.info("bot.cycle_complete", cycle=cycle_count)
                except Exception as e:
                    log.error("bot.cycle_error", error=str(e), exc_info=True)
                    if self.notifier:
                        await self.notifier.send(f"⚠️ Cycle error: {str(e)[:200]}")
                    await asyncio.sleep(10)

                # Wait for next candle close
                await self._wait_for_next_candle()

        except asyncio.CancelledError:
            log.info("bot.cancelled")
        finally:
            await self.shutdown()

    async def _trading_cycle(self) -> None:
        """Single iteration of the trading loop."""
        # 1. Fetch latest candle data
        market_data = await self.data_feed.get_latest_data(
            self.config["symbols"]["active"],
            self.config["timeframes"]
        )

        # 2. Update risk manager state (balance + positions = 2 REST calls)
        await self.risk_manager.update_state()

        # 2b. Feed price data to risk manager for correlation + ATR cache
        primary_tf = self.config["timeframes"]["primary"]
        for symbol, data in market_data.items():
            df = data.get(primary_tf)
            if df is not None and len(df) > 20:
                self.risk_manager.update_price_cache(symbol, df["close"])
                from utils.helpers import calculate_atr
                atr = calculate_atr(df)
                if not atr.empty and not pd.isna(atr.iloc[-1]):
                    self.risk_manager.update_atr_cache(symbol, float(atr.iloc[-1]))

        # 3. Check circuit breakers
        if self.risk_manager.circuit_breaker_active:
            log.warning("bot.circuit_breaker_active",
                        reason=self.risk_manager.circuit_breaker_reason)
            return

        # 4. Generate signals (already filtered through risk manager internally)
        approved_signals = await self.master_strategy.generate_signals(market_data)

        # 5. Execute approved signals
        for sig in approved_signals:
            await self._execute_signal(sig)
            await asyncio.sleep(1)

        # 6. Manage existing positions (trailing stops, TP monitoring)
        await self._manage_positions()

    async def _execute_signal(self, signal: dict) -> None:
        """Execute a trading signal."""
        symbol = signal["symbol"]
        side = signal["side"]

        log.info("bot.executing_signal", symbol=symbol, side=side,
                 strategy=signal.get("strategy"), confidence=signal.get("confidence"))

        try:
            # Calculate position size
            size = self.risk_manager.calculate_position_size(
                symbol=symbol,
                entry_price=signal["entry_price"],
                stop_loss=signal["stop_loss"],
                leverage=signal.get("leverage", self.config["risk"]["leverage"]["default"]),
            )

            if size <= 0:
                log.info("bot.signal_skipped_zero_size", symbol=symbol)
                return

            mode = self.config["general"]["mode"]
            if mode == "paper":
                log.info("bot.paper_trade", symbol=symbol, side=side, size=size)
                if self.notifier:
                    await self.notifier.send(
                        f"📝 PAPER {side.upper()} {symbol}\n"
                        f"Size: {size:.4f} | Entry: {signal['entry_price']:.4f}\n"
                        f"SL: {signal['stop_loss']:.4f} | Strategy: {signal.get('strategy')}"
                    )
                return

            # LIVE EXECUTION
            order = await self.exchange.place_order(
                symbol=symbol,
                side=side,
                size=size,
                order_type=self.config["execution"]["order_type"],
                leverage=signal.get("leverage", self.config["risk"]["leverage"]["default"]),
                stop_loss=signal["stop_loss"],
                take_profit_levels=signal.get("take_profit_levels"),
                reduce_only=False,
            )

            log.info("bot.ORDER_FILLED", order_id=order.get("id"),
                     symbol=symbol, side=side, size=size)

            # Register TP levels for bot-side monitoring (fallback)
            tp_levels = signal.get("take_profit_levels", [])
            if tp_levels:
                # Map signal side to position side for TP tracker
                pos_side = "long" if side == "buy" else "short"
                self.risk_manager.register_tp_levels(
                    symbol=symbol,
                    side=pos_side,
                    entry_price=signal["entry_price"],
                    size=size,
                    tp_levels=tp_levels,
                )

            # Track SL/TP order IDs for selective cancellation
            self.risk_manager.register_order_ids(
                symbol=symbol,
                sl_order_id=order.get("_sl_order_id"),
                tp_order_ids=order.get("_tp_order_ids", []),
            )

            # Log trade to file
            self._log_trade({
                "time": datetime.now(timezone.utc).isoformat(),
                "symbol": symbol,
                "side": side,
                "size": size,
                "entry_price": signal["entry_price"],
                "stop_loss": signal["stop_loss"],
                "leverage": signal.get("leverage"),
                "strategy": signal.get("strategy"),
                "confidence": signal.get("confidence"),
                "order_id": order.get("id"),
            })

            # Telegram alert
            if self.notifier:
                emoji = "🟢" if side == "buy" else "🔴"
                tp_text = ""
                if tp_levels:
                    tp_text = "\nTP targets:"
                    for i, tp in enumerate(tp_levels):
                        tp_text += f"\n  L{i+1}: ${tp['price']:.4f} ({tp['size_pct']}%)"
                await self.notifier.send(
                    f"{emoji} <b>{side.upper()} {symbol}</b>\n"
                    f"Size: {size:.4f} | Entry: ~${signal['entry_price']:.2f}\n"
                    f"SL: ${signal['stop_loss']:.2f}\n"
                    f"Strategy: {signal.get('strategy')} | Confidence: {signal.get('confidence', 0):.2f}\n"
                    f"Leverage: {signal.get('leverage', self.config['risk']['leverage']['default'])}x"
                    f"{tp_text}"
                )

        except Exception as e:
            log.error("bot.execution_error", symbol=symbol, error=str(e), exc_info=True)
            if self.notifier:
                await self.notifier.send(f"❌ Execution error on {symbol}: {str(e)[:200]}")

    async def _manage_positions(self) -> None:
        """Manage open positions: trailing stops, TP levels."""
        try:
            positions = await self.exchange.get_positions()
            for pos in positions:
                if abs(pos.get("size", 0)) == 0:
                    continue
                await self.risk_manager.manage_position(pos)
        except Exception as e:
            log.error("bot.position_mgmt_error", error=str(e)[:100])

    async def _check_funding_rates(self) -> None:
        """Monitor funding rates (every 30 min)."""
        try:
            for symbol in self.config["symbols"]["active"]:
                funding = await self.data_feed.get_funding_rate(symbol)
                if funding and abs(funding.get("rate", 0)) > self.config["risk"]["circuit_breakers"]["max_funding_rate"]:
                    log.warning("bot.high_funding", symbol=symbol, rate=funding["rate"])
                await asyncio.sleep(1)
        except Exception as e:
            log.error("bot.funding_check_error", error=str(e)[:100])

    async def _daily_summary(self) -> None:
        """Send daily P&L summary."""
        if not self.notifier:
            return
        try:
            balance = await self.exchange.get_balance()
            pnl = await self.risk_manager.get_daily_pnl()
            positions = await self.exchange.get_positions()

            pos_text = ""
            for p in positions:
                emoji = "🟢" if p["unrealized_pnl"] >= 0 else "🔴"
                pos_text += f"\n  {emoji} {p['symbol']}: ${p['unrealized_pnl']:+.2f}"

            await self.notifier.send(
                f"📊 <b>Daily Summary</b>\n"
                f"Balance: <b>${balance:.2f}</b>\n"
                f"Daily P&L: {pnl['pct']:+.2f}% (${pnl['realized']:+.2f})\n"
                f"Open Positions: {len(positions)}{pos_text}\n"
                f"Drawdown: {pnl['drawdown_pct']:.2f}%\n"
                f"Consecutive Losses: {pnl['consecutive_losses']}"
            )
        except Exception as e:
            log.error("bot.daily_summary_error", error=str(e)[:100])

    async def _health_check(self) -> None:
        """Verify exchange connectivity (every 2 min)."""
        try:
            ok = await self.exchange.ping()
            if not ok:
                log.error("bot.health_check_failed")
                if self.notifier:
                    await self.notifier.send("🔴 Health check failed — exchange unreachable")
        except Exception as e:
            log.error("bot.health_check_error", error=str(e)[:100])

    async def _recalculate_risk(self) -> None:
        """Periodic risk recalculation (every 10 min)."""
        try:
            await self.risk_manager.update_state()
        except Exception as e:
            log.error("bot.risk_recalc_error", error=str(e)[:100])

    async def _wait_for_next_candle(self) -> None:
        """Wait until the next candle close for the primary timeframe."""
        tf = self.config["timeframes"]["primary"]
        tf_seconds = _timeframe_to_seconds(tf)
        now = datetime.now(timezone.utc).timestamp()
        next_close = (int(now // tf_seconds) + 1) * tf_seconds
        wait_time = max(next_close - now + 3, 5)  # +3s buffer, minimum 5s
        log.info("bot.waiting_for_candle", seconds=round(wait_time, 0),
                 timeframe=tf)
        await asyncio.sleep(wait_time)

    async def _run_backtest(self) -> None:
        from backtests.backtest_engine import BacktestEngine
        engine = BacktestEngine(self.config)
        results = await engine.run()
        engine.print_report(results)

    def _log_trade(self, trade: dict) -> None:
        """Append trade to JSON log file."""
        try:
            trades = []
            if self.trades_file.exists():
                with open(self.trades_file) as f:
                    trades = json.load(f)
            trades.append(trade)
            if len(trades) > 1000:
                trades = trades[-1000:]
            with open(self.trades_file, "w") as f:
                json.dump(trades, f, indent=2, default=str)
        except Exception:
            pass

    async def shutdown(self) -> None:
        """Graceful shutdown."""
        log.info("bot.shutting_down")
        self.running = False

        if self.scheduler and self.scheduler.running:
            self.scheduler.shutdown(wait=False)

        if self.exchange:
            try:
                await self.exchange.disconnect()
            except Exception as e:
                log.error("bot.shutdown_error", error=str(e)[:100])

        if self.notifier:
            await self.notifier.stop_command_polling()
            await self.notifier.send("🛑 HyperQuant shut down gracefully")

        log.info("bot.shutdown_complete")


def _timeframe_to_seconds(tf: str) -> int:
    units = {"s": 1, "m": 60, "h": 3600, "d": 86400, "w": 604800}
    return int(tf[:-1]) * units[tf[-1]]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="HyperQuant Trading Bot")
    parser.add_argument("--mode", choices=["live", "paper", "backtest"],
                        help="Override config mode")
    parser.add_argument("--network", choices=["testnet", "mainnet"],
                        help="Override config network")
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--symbols", nargs="+", help="Override symbol list")
    return parser.parse_args()


async def main():
    args = parse_args()
    config = get_config()

    # CLI overrides
    if args.mode:
        config["general"]["mode"] = args.mode
    if args.network:
        config["general"]["network"] = args.network
    if args.symbols:
        config["symbols"]["active"] = args.symbols

    setup_logging(config.get("general", {}).get("log_level", "INFO"))

    bot = TradingBot(config)

    # Windows-compatible signal handling
    if sys.platform != "win32":
        loop = asyncio.get_running_loop()
        for sig in (signal.SIGINT, signal.SIGTERM):
            loop.add_signal_handler(sig, lambda: asyncio.create_task(bot.shutdown()))

    await bot.run()


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("\nBot stopped by user.")
    except Exception as e:
        print(f"Fatal error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
