"""
Telegram notification system + interactive bot commands.
Uses direct HTTP requests for reliability on Windows.

Supported commands:
  /status    — Full status overview (balance, P&L, positions, uptime)
  /positions — Detailed open positions with unrealized P&L and TP tracking
  /risk      — Risk manager status (drawdown, circuit breakers, regime)
  /trades    — Recent trade history
  /stop      — Emergency stop (cancel all orders, pause trading)
  /resume    — Resume trading after emergency stop
  /pnl       — Daily, weekly, and total P&L performance
  /close     — Close position (e.g. /close BTC, /close all)
  /restart   — Restart the trading bot
  /help      — Show available commands
"""

import asyncio
import functools
import time
import threading
from datetime import datetime, timezone

import numpy as np
import requests
import structlog

log = structlog.get_logger()


class TelegramNotifier:
    """Sends Telegram alerts + polls for user commands via getUpdates."""

    def __init__(self, config: dict):
        self.enabled = config["telegram"]["enabled"]
        self.token = config["telegram"].get("token", "")
        self.chat_id = str(config["telegram"].get("chat_id", ""))
        self.alert_types = set(config["telegram"].get("alert_on", []))

        # Disable if credentials are missing or template placeholders
        if (not self.token or not self.chat_id
                or self.token.startswith("${") or self.chat_id.startswith("${")):
            self.enabled = False
            if config["telegram"]["enabled"]:
                log.info("telegram.disabled", reason="missing credentials")

        self._api_base = f"https://api.telegram.org/bot{self.token}"
        self._send_url = f"{self._api_base}/sendMessage"
        self._updates_url = f"{self._api_base}/getUpdates"

        # Command polling state
        self._last_update_id = 0
        self._bot_ref = None  # Will be set by TradingBot
        self._command_handlers = {}
        self._polling = False

    def set_bot_reference(self, bot):
        """Set reference to TradingBot for command handlers."""
        self._bot_ref = bot

    # ─── Sending Messages ─────────────────────────────────────

    def _send_sync(self, message: str) -> None:
        """Send message synchronously."""
        for attempt in range(3):
            try:
                if len(message) > 4000:
                    message = message[:3997] + "..."
                resp = requests.post(
                    self._send_url,
                    json={"chat_id": self.chat_id, "text": message, "parse_mode": "HTML"},
                    timeout=10,
                )
                data = resp.json()
                if data.get("ok"):
                    return
                # Handle chat migration (group → supergroup)
                if data.get("parameters", {}).get("migrate_to_chat_id"):
                    new_id = str(data["parameters"]["migrate_to_chat_id"])
                    log.info("telegram.chat_migrated", old=self.chat_id, new=new_id)
                    self.chat_id = new_id
                    continue  # Retry with new chat_id
                log.warning("telegram.api_error", response=data)
                return
            except Exception as e:
                if attempt == 2:
                    log.warning("telegram.send_error", error=str(e)[:100])
                time.sleep(1)

    async def send(self, message: str, alert_type: str = "info") -> None:
        """Send a Telegram message asynchronously."""
        if not self.enabled:
            return
        loop = asyncio.get_running_loop()
        await loop.run_in_executor(None, functools.partial(self._send_sync, message))

    async def send_trade_alert(self, trade: dict) -> None:
        """Format and send a trade alert."""
        side_emoji = "🟢" if trade["side"] == "buy" else "🔴"
        msg = (
            f"{side_emoji} <b>{trade['side'].upper()} {trade['symbol']}</b>\n"
            f"Strategy: {trade.get('strategy', 'N/A')}\n"
            f"Size: {trade.get('size', 0):.4f}\n"
            f"Entry: ${trade.get('entry_price', 0):.2f}\n"
            f"SL: ${trade.get('stop_loss', 0):.2f}\n"
            f"Leverage: {trade.get('leverage', 1)}x\n"
            f"Confidence: {trade.get('confidence', 0):.2f}"
        )
        await self.send(msg, alert_type="entry")

    async def send_pnl_update(self, pnl_data: dict) -> None:
        """Send P&L update."""
        emoji = "📈" if pnl_data.get("pct", 0) >= 0 else "📉"
        msg = (
            f"{emoji} <b>P&L Update</b>\n"
            f"Daily: {pnl_data.get('pct', 0):+.2f}%\n"
            f"Realized: ${pnl_data.get('realized', 0):+.2f}\n"
            f"Unrealized: ${pnl_data.get('unrealized', 0):+.2f}\n"
            f"Equity: ${pnl_data.get('equity', 0):.2f}"
        )
        await self.send(msg, alert_type="daily_summary")

    # ─── Command Polling ──────────────────────────────────────

    async def start_command_polling(self) -> None:
        """Start polling for Telegram commands in background."""
        if not self.enabled:
            return
        self._polling = True
        asyncio.create_task(self._poll_commands_loop())
        log.info("telegram.command_polling_started")

    async def stop_command_polling(self) -> None:
        """Stop command polling."""
        self._polling = False

    async def _poll_commands_loop(self) -> None:
        """Poll for new messages every 5 seconds."""
        while self._polling:
            try:
                await self._check_commands()
            except asyncio.CancelledError:
                break
            except Exception as e:
                log.warning("telegram.poll_error", error=str(e)[:100])
            await asyncio.sleep(5)

    async def _check_commands(self) -> None:
        """Check for new commands via getUpdates."""
        loop = asyncio.get_running_loop()
        updates = await loop.run_in_executor(None, self._get_updates_sync)
        if not updates:
            return

        for update in updates:
            update_id = update.get("update_id", 0)
            if update_id <= self._last_update_id:
                continue
            self._last_update_id = update_id

            msg = update.get("message", {})
            text = msg.get("text", "").strip()
            chat_id = str(msg.get("chat", {}).get("id", ""))

            # Only respond to commands from our chat
            if chat_id != self.chat_id:
                continue

            if text.startswith("/"):
                command = text.split()[0].lower().split("@")[0]  # Handle /cmd@botname
                log.info("telegram.command_received", command=command)
                await self._handle_command(command, text)

    def _get_updates_sync(self) -> list:
        """Fetch updates from Telegram API."""
        try:
            resp = requests.get(
                self._updates_url,
                params={
                    "offset": self._last_update_id + 1,
                    "timeout": 1,
                    "allowed_updates": '["message"]',
                },
                timeout=5,
            )
            data = resp.json()
            if data.get("ok"):
                return data.get("result", [])
        except Exception:
            pass
        return []

    async def _handle_command(self, command: str, full_text: str = "") -> None:
        """Route command to appropriate handler."""
        if not self._bot_ref:
            await self.send("⚠️ Bot not fully initialized yet.")
            return

        handlers = {
            "/update": self._cmd_update,
            "/status": self._cmd_update,
            "/positions": self._cmd_positions,
            "/risk": self._cmd_risk,
            "/trades": self._cmd_trades,
            "/stop": self._cmd_stop,
            "/resume": self._cmd_resume,
            "/pnl": self._cmd_pnl,
            "/close": self._cmd_close,
            "/cancel": self._cmd_cancel,
            "/restart": self._cmd_restart,
            "/help": self._cmd_help,
            "/start": self._cmd_help,
        }

        handler = handlers.get(command)
        if handler:
            try:
                if command == "/close":
                    await handler(full_text)
                else:
                    await handler()
            except Exception as e:
                await self.send(f"❌ Command error: {str(e)[:200]}")
        else:
            await self.send(f"❓ Unknown command: {command}\nType /help for available commands.")

    # ─── Command Handlers ─────────────────────────────────────

    async def _cmd_update(self) -> None:
        """/update — Full status overview."""
        bot = self._bot_ref
        try:
            balance = await bot.exchange.get_balance()
            positions = await bot.exchange.get_positions()
            risk = bot.risk_manager.get_risk_summary()
            uptime = datetime.now(timezone.utc) - bot.start_time

            total_unrealized = sum(p.get("unrealized_pnl", 0) for p in positions)
            total_notional = sum(p.get("notional", 0) for p in positions)

            # Position summary
            pos_lines = ""
            for p in positions:
                emoji = "🟢" if p["unrealized_pnl"] >= 0 else "🔴"
                side_emoji = "📈" if p["side"] == "long" else "📉"
                pos_lines += (
                    f"\n  {side_emoji} {p['symbol'].split('/')[0]}: "
                    f"{p['side'].upper()} {emoji} ${p['unrealized_pnl']:+.2f}"
                )

            if not pos_lines:
                pos_lines = "\n  No open positions"

            hours = int(uptime.total_seconds() // 3600)
            mins = int((uptime.total_seconds() % 3600) // 60)

            msg = (
                f"📊 <b>HyperQuant Status</b>\n"
                f"━━━━━━━━━━━━━━━━━━━━\n"
                f"💰 Balance: <b>${balance:.2f}</b>\n"
                f"📈 Unrealized P&L: <b>${total_unrealized:+.2f}</b>\n"
                f"📊 Daily P&L: <b>{risk['daily_pnl_pct']:+.2f}%</b>\n"
                f"📉 Drawdown: {risk['drawdown_pct']:.2f}%\n"
                f"━━━━━━━━━━━━━━━━━━━━\n"
                f"📂 Open Positions: {len(positions)}/{bot.config['risk']['max_open_positions']}\n"
                f"💸 Total Exposure: ${total_notional:.2f}\n"
                f"{pos_lines}\n"
                f"━━━━━━━━━━━━━━━━━━━━\n"
                f"🔄 Mode: {bot.config['general']['mode']}\n"
                f"🌐 Network: {bot.config['general']['network']}\n"
                f"⏱ Uptime: {hours}h {mins}m\n"
                f"🛡 Circuit Breaker: {'🔴 ACTIVE' if risk['circuit_breaker'] else '🟢 OFF'}\n"
                f"📊 Risk/Trade: {risk['risk_per_trade_pct']:.3f}%"
            )
            await self.send(msg)
        except Exception as e:
            await self.send(f"❌ Error fetching status: {str(e)[:200]}")

    async def _cmd_positions(self) -> None:
        """/positions — Detailed position info with TP tracking."""
        bot = self._bot_ref
        try:
            positions = await bot.exchange.get_positions()

            if not positions:
                await self.send("📂 No open positions.")
                return

            msg = "📂 <b>Open Positions</b>\n━━━━━━━━━━━━━━━━━━━━"
            for p in positions:
                pnl_emoji = "🟢" if p["unrealized_pnl"] >= 0 else "🔴"
                pnl_pct = (p["unrealized_pnl"] / (p["notional"] / p["leverage"])) * 100 if p["notional"] > 0 else 0

                # TP tracking info
                tp_info = ""
                tp_data = bot.risk_manager._tp_tracker.get(p["symbol"])
                if tp_data:
                    filled = sum(1 for l in tp_data["levels"] if l["filled"])
                    total = len(tp_data["levels"])
                    remaining_pct = round(tp_data["remaining_size"] / tp_data["original_size"] * 100, 1) if tp_data["original_size"] > 0 else 0
                    tp_info = f"\n  🎯 TP: {filled}/{total} filled | {remaining_pct:.0f}% remaining"

                # Trailing stop info
                ts_info = ""
                ts = bot.risk_manager._trailing_stops.get(p["symbol"])
                if ts:
                    ts_info = f"\n  🛑 Stop: ${ts['current_stop']:.4f} {'🛡BE' if ts['breakeven_triggered'] else ''}"

                msg += (
                    f"\n\n{pnl_emoji} <b>{p['symbol']}</b>\n"
                    f"  Side: {p['side'].upper()} | Lev: {p['leverage']:.0f}x\n"
                    f"  Size: {p['size']:.4f}\n"
                    f"  Entry: ${p['entry_price']:.4f}\n"
                    f"  Mark:  ${p['mark_price']:.4f}\n"
                    f"  P&L: <b>${p['unrealized_pnl']:+.4f}</b> ({pnl_pct:+.2f}%)\n"
                    f"  Liq: ${p['liquidation_price']:.4f}"
                    f"{tp_info}{ts_info}"
                )

            total = sum(p["unrealized_pnl"] for p in positions)
            msg += f"\n\n━━━━━━━━━━━━━━━━━━━━\n💰 Total Unrealized: <b>${total:+.4f}</b>"
            await self.send(msg)
        except Exception as e:
            await self.send(f"❌ Error: {str(e)[:200]}")

    async def _cmd_risk(self) -> None:
        """/risk — Risk manager status with regime info."""
        bot = self._bot_ref
        risk = bot.risk_manager.get_risk_summary()

        msg = (
            f"🛡 <b>Risk Status</b>\n"
            f"━━━━━━━━━━━━━━━━━━━━\n"
            f"💰 Equity: ${risk['equity']:.2f}\n"
            f"🏔 Peak Equity: ${risk['peak_equity']:.2f}\n"
            f"📉 Current Drawdown: {risk['drawdown_pct']:.2f}%\n"
            f"📊 Daily P&L: {risk['daily_pnl_pct']:+.2f}%\n"
            f"📈 Weekly P&L: {risk['weekly_pnl_pct']:+.2f}%\n"
            f"━━━━━━━━━━━━━━━━━━━━\n"
            f"📂 Open Positions: {risk['open_positions']}\n"
            f"💸 Total Exposure: ${risk['total_exposure']:.2f}\n"
            f"📊 Risk/Trade: {risk['risk_per_trade_pct']:.3f}%\n"
            f"⚡ Leverage: {risk['effective_leverage']}x\n"
            f"━━━━━━━━━━━━━━━━━━━━\n"
            f"🔴 Consecutive Losses: {risk['consecutive_losses']}\n"
            f"🛡 Circuit Breaker: {'🔴 ACTIVE — ' + risk['circuit_breaker_reason'] if risk['circuit_breaker'] else '🟢 Inactive'}\n"
        )
        if risk['circuit_breaker_until']:
            msg += f"⏰ Resumes: {risk['circuit_breaker_until']}\n"

        # TP tracker summary
        tp_tracker = risk.get("tp_tracker", {})
        if tp_tracker:
            msg += "\n━━━━━━━━━━━━━━━━━━━━\n🎯 <b>TP Tracker</b>\n"
            for symbol, tp_info in tp_tracker.items():
                coin = symbol.split("/")[0] if "/" in symbol else symbol
                msg += f"  {coin}: {tp_info['levels_filled']}/{tp_info['total_levels']} filled ({tp_info['remaining_pct']:.0f}% left)\n"

        # Regime info
        if hasattr(bot, 'master_strategy'):
            regimes = bot.master_strategy.get_regime_summary()
            if regimes:
                msg += "\n━━━━━━━━━━━━━━━━━━━━\n📊 <b>Market Regimes</b>\n"
                regime_emojis = {"trending": "📈", "ranging": "↔️", "volatile": "⚡", "unknown": "❓"}
                for symbol, regime in regimes.items():
                    coin = symbol.split("/")[0] if "/" in symbol else symbol
                    msg += f"  {regime_emojis.get(regime, '❓')} {coin}: {regime}\n"

        await self.send(msg)

    async def _cmd_trades(self) -> None:
        """/trades — Recent trade history."""
        bot = self._bot_ref
        trades = bot.risk_manager.trade_history[-10:]  # Last 10

        if not trades:
            await self.send("📋 No trades recorded yet.")
            return

        msg = "📋 <b>Recent Trades</b>\n━━━━━━━━━━━━━━━━━━━━"
        for t in reversed(trades):
            emoji = "🟢" if t.get("pnl", 0) >= 0 else "🔴"
            msg += (
                f"\n{emoji} {t.get('symbol', '?')} {t.get('side', '?').upper()}\n"
                f"  P&L: ${t.get('pnl', 0):+.4f}\n"
                f"  Time: {t.get('close_time', t.get('time', '?'))}\n"
            )

        await self.send(msg)

    async def _cmd_stop(self) -> None:
        """/stop — Emergency stop."""
        bot = self._bot_ref
        await self.send("🚨 <b>EMERGENCY STOP INITIATED</b>\nCancelling all open orders...")
        try:
            await bot.exchange.cancel_all_orders()
            bot.risk_manager.circuit_breaker_active = True
            bot.risk_manager.circuit_breaker_reason = "Manual emergency stop via /stop"
            await self.send(
                "✅ All orders cancelled.\n"
                "🛡 Circuit breaker ACTIVATED.\n"
                "⚠️ Open positions remain — close manually if needed.\n"
                "Type /resume to re-enable trading."
            )
        except Exception as e:
            await self.send(f"❌ Error during emergency stop: {str(e)[:200]}")

    async def _cmd_resume(self) -> None:
        """/resume — Resume trading after emergency stop."""
        bot = self._bot_ref
        bot.risk_manager.circuit_breaker_active = False
        bot.risk_manager.circuit_breaker_reason = ""
        bot.risk_manager.circuit_breaker_until = None
        await self.send("🟢 <b>Trading RESUMED</b>\nCircuit breaker cleared. Bot will trade on next cycle.")

    async def _cmd_pnl(self) -> None:
        """/pnl — Detailed P&L performance summary."""
        bot = self._bot_ref
        try:
            risk = bot.risk_manager.get_risk_summary()
            balance = await bot.exchange.get_balance()
            positions = await bot.exchange.get_positions()

            total_unrealized = sum(p.get("unrealized_pnl", 0) for p in positions)
            trades = bot.risk_manager.trade_history

            # Calculate stats
            total_trades = len(trades)
            wins = sum(1 for t in trades if t.get("pnl", 0) > 0)
            losses = sum(1 for t in trades if t.get("pnl", 0) < 0)
            win_rate = (wins / total_trades * 100) if total_trades > 0 else 0
            total_realized = sum(t.get("pnl", 0) for t in trades)
            avg_win = np.mean([t["pnl"] for t in trades if t.get("pnl", 0) > 0]) if wins > 0 else 0
            avg_loss = np.mean([t["pnl"] for t in trades if t.get("pnl", 0) < 0]) if losses > 0 else 0
            profit_factor = abs(sum(t["pnl"] for t in trades if t.get("pnl", 0) > 0) / sum(t["pnl"] for t in trades if t.get("pnl", 0) < 0)) if losses > 0 and sum(t["pnl"] for t in trades if t.get("pnl", 0) < 0) != 0 else 0

            msg = (
                f"📊 <b>Performance Report</b>\n"
                f"━━━━━━━━━━━━━━━━━━━━\n"
                f"💰 Balance: <b>${balance:.2f}</b>\n"
                f"📈 Unrealized: ${total_unrealized:+.2f}\n"
                f"━━━━━━━━━━━━━━━━━━━━\n"
                f"📊 Daily P&L: <b>{risk['daily_pnl_pct']:+.2f}%</b>\n"
                f"📈 Weekly P&L: <b>{risk['weekly_pnl_pct']:+.2f}%</b>\n"
                f"📉 Max Drawdown: {risk['drawdown_pct']:.2f}%\n"
                f"━━━━━━━━━━━━━━━━━━━━\n"
                f"📋 Total Trades: {total_trades}\n"
                f"✅ Wins: {wins} | ❌ Losses: {losses}\n"
                f"🎯 Win Rate: <b>{win_rate:.1f}%</b>\n"
                f"💵 Avg Win: ${avg_win:+.2f}\n"
                f"💸 Avg Loss: ${avg_loss:+.2f}\n"
                f"📊 Profit Factor: {profit_factor:.2f}\n"
                f"💰 Total Realized: <b>${total_realized:+.2f}</b>"
            )
            await self.send(msg)
        except Exception as e:
            await self.send(f"❌ Error: {str(e)[:200]}")

    async def _cmd_close(self, full_text: str = "") -> None:
        """/close — Close a position. Usage: /close BTC or /close all"""
        bot = self._bot_ref
        parts = full_text.strip().split()

        if len(parts) < 2:
            await self.send("⚠️ Usage: /close BTC or /close all")
            return

        target = parts[1].upper()

        try:
            positions = await bot.exchange.get_positions()
            if not positions:
                await self.send("📂 No open positions to close.")
                return

            if target == "ALL":
                await self.send(f"🔄 Closing all {len(positions)} positions...")
                for p in positions:
                    try:
                        await bot.exchange.close_position(p["symbol"], p["size"], p["side"])
                        await self.send(f"✅ Closed {p['symbol']} ({p['side'].upper()})")
                        bot.risk_manager.clear_trailing_stop(p["symbol"])
                    except Exception as e:
                        await self.send(f"❌ Failed to close {p['symbol']}: {str(e)[:100]}")
                    await asyncio.sleep(1)
                await self.send("✅ All positions closed.")
            else:
                # Find matching position
                matching = [p for p in positions if target in p["symbol"].upper()]
                if not matching:
                    await self.send(f"❌ No open position found for {target}")
                    return

                p = matching[0]
                await self.send(f"🔄 Closing {p['symbol']} ({p['side'].upper()}, size: {p['size']:.4f})...")
                await bot.exchange.close_position(p["symbol"], p["size"], p["side"])
                bot.risk_manager.clear_trailing_stop(p["symbol"])
                await self.send(f"✅ Closed {p['symbol']} — P&L: ${p['unrealized_pnl']:+.4f}")
        except Exception as e:
            await self.send(f"❌ Error: {str(e)[:200]}")

    async def _cmd_cancel(self) -> None:
        """/cancel — Cancel all open orders."""
        bot = self._bot_ref
        try:
            orders = await bot.exchange.get_open_orders()
            if not orders:
                await self.send("📋 No open orders to cancel.")
                return
            await self.send(f"🔄 Cancelling {len(orders)} open orders...")
            cancelled = await bot.exchange.cancel_all_orders()
            # Clear tracked order IDs
            bot.risk_manager._order_ids.clear()
            bot.risk_manager._save_tp_state()
            await self.send(f"✅ Cancelled {cancelled} orders.\n⚠️ TP/SL orders cleared — bot will re-place them next cycle.")
        except Exception as e:
            await self.send(f"❌ Error: {str(e)[:200]}")

    async def _cmd_restart(self) -> None:
        """/restart — Restart the trading bot process."""
        await self.send("🔄 <b>RESTART REQUESTED</b>\nShutting down for restart...")
        bot = self._bot_ref
        try:
            bot.running = False
            await self.send("✅ Bot stopping. Use your process manager (tmux/systemd) to auto-restart.")
        except Exception as e:
            await self.send(f"❌ Error: {str(e)[:200]}")

    async def _cmd_help(self) -> None:
        """/help — Show available commands."""
        msg = (
            "🤖 <b>HyperQuant Commands</b>\n"
            "━━━━━━━━━━━━━━━━━━━━\n"
            "/status — Full status overview\n"
            "/positions — Open positions + TP/SL tracking\n"
            "/risk — Risk manager, drawdown, regime\n"
            "/trades — Recent trade history\n"
            "/pnl — Detailed P&L performance\n"
            "/close — Close position (e.g. /close BTC)\n"
            "/cancel — Cancel all open orders\n"
            "/stop — 🚨 Emergency stop (cancel orders)\n"
            "/resume — Resume trading after stop\n"
            "/restart — Restart the bot\n"
            "/help — This message"
        )
        await self.send(msg)
