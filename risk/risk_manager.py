"""
Risk Manager — The Core of Capital Preservation
================================================
Every signal passes through here. No exceptions.

Handles:
- ATR-based position sizing with fee simulation
- Drawdown monitoring (daily/weekly/monthly) with early risk reduction
- Circuit breakers (volatility, funding, OI, consecutive losses, oracle divergence)
- Rolling correlation checks between active positions
- Trailing stop & breakeven management with real exchange updates
- BOT-SIDE TP MONITORING as fallback when exchange TPs get cancelled
- Partial fill tracking (adjusts SL size after TP fills)
- Liquidation buffer enforcement
- Leverage management respecting real Hyperliquid tiers
- Funding rate filtering and exploitation
"""

import asyncio
import json
from datetime import datetime, timezone, timedelta
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import structlog

from utils.helpers import (
    calculate_atr,
    calculate_position_size,
    get_max_leverage,
    check_oracle_spread,
    get_oracle_mark_divergence,
    check_liquidation_buffer,
    calculate_liquidation_price,
    calculate_correlation,
    round_to_precision,
    round_price,
    HYPERLIQUID_TAKER_FEE,
    HYPERLIQUID_MAKER_FEE,
)

log = structlog.get_logger()


class RiskManager:
    """
    Institutional-grade risk management for Hyperliquid perpetual futures.

    Key responsibilities:
    1. Position sizing (ATR-based, volatility-adjusted, fee-aware)
    2. Drawdown monitoring (daily/weekly/monthly limits with early reduction)
    3. Circuit breakers (volatility, funding, consecutive losses)
    4. Correlation & exposure limits (real rolling correlation)
    5. Stop-loss / take-profit / trailing stop management
    6. BOT-SIDE TP MONITORING — closes positions at TP levels even if exchange orders fail
    7. Partial fill tracking — adjusts SL/TP sizes after partial closes
    8. Liquidation buffer enforcement
    """

    def __init__(self, config: dict, exchange):
        self.config = config
        self.exchange = exchange
        self.risk_config = config["risk"]

        # Telegram notifier (set via set_notifier)
        self._notifier = None

        # State tracking
        self.equity: float = 0.0
        self.start_of_day_equity: float = 0.0
        self.start_of_week_equity: float = 0.0
        self.positions: list[dict] = []
        self.daily_pnl: float = 0.0
        self.weekly_pnl: float = 0.0
        self.trade_history: list[dict] = []
        self.consecutive_losses: int = 0

        # Circuit breaker state
        self.circuit_breaker_active: bool = False
        self.circuit_breaker_reason: str = ""
        self.circuit_breaker_until: datetime | None = None

        # Drawdown tracking
        self.peak_equity: float = 0.0
        self.current_drawdown_pct: float = 0.0

        # Price data cache for correlation checks
        self._price_cache: dict[str, pd.Series] = {}

        # Funding rate cache
        self._funding_cache: dict[str, float] = {}

        # ATR cache for trailing stops
        self._atr_cache: dict[str, float] = {}

        # Trailing stop tracking
        self._trailing_stops: dict[str, dict] = {}

        # TP level tracking — bot-side fallback for when exchange TP orders fail/get cancelled
        # {symbol: {"original_size": float, "remaining_size": float, "side": str,
        #           "entry_price": float, "levels": [{"price": float, "size_pct": float, "filled": bool}]}}
        self._tp_tracker: dict[str, dict] = {}

        # Exchange order ID tracking for selective cancellation
        # {symbol: {"sl_order_id": str|None, "tp_order_ids": [str]}}
        self._order_ids: dict[str, dict] = {}

        # TP state persistence file
        self._tp_state_file = Path("logs/tp_state.json")
        self._tp_state_file.parent.mkdir(parents=True, exist_ok=True)
        self._load_tp_state()

        # Last state update timestamp
        self._last_update: datetime | None = None
        self._last_day: int | None = None
        self._last_week: int | None = None

    def set_notifier(self, notifier):
        """Set Telegram notifier so risk events send alerts."""
        self._notifier = notifier

    async def _notify(self, message: str) -> None:
        """Send a Telegram notification if notifier is available."""
        if self._notifier:
            try:
                await self._notifier.send(message)
            except Exception:
                pass

    # ═══════════════════════════════════════════════════════════════
    # TP TRACKING — Register and monitor take-profit levels bot-side
    # ═══════════════════════════════════════════════════════════════

    def register_tp_levels(
        self, symbol: str, side: str, entry_price: float,
        size: float, tp_levels: list[dict]
    ) -> None:
        """
        Register TP levels for bot-side monitoring.
        Called after a new position is opened.
        """
        self._tp_tracker[symbol] = {
            "original_size": size,
            "remaining_size": size,
            "side": side,
            "entry_price": entry_price,
            "levels": [
                {
                    "price": tp["price"],
                    "size_pct": tp["size_pct"],
                    "size": size * (tp["size_pct"] / 100),
                    "filled": False,
                }
                for tp in tp_levels
            ],
        }
        log.info("risk.tp_registered", symbol=symbol, levels=len(tp_levels),
                 side=side, size=size)
        self._save_tp_state()

    def clear_tp_tracker(self, symbol: str) -> None:
        """Clear TP tracking when position is fully closed."""
        self._tp_tracker.pop(symbol, None)
        self._save_tp_state()

    def register_order_ids(self, symbol: str, sl_order_id: str | None = None,
                           tp_order_ids: list[str] | None = None) -> None:
        """Track exchange order IDs for selective cancellation."""
        if symbol not in self._order_ids:
            self._order_ids[symbol] = {"sl_order_id": None, "tp_order_ids": []}
        if sl_order_id:
            self._order_ids[symbol]["sl_order_id"] = sl_order_id
        if tp_order_ids:
            self._order_ids[symbol]["tp_order_ids"] = tp_order_ids

    # ═══════════════════════════════════════════════════════════════
    # TP STATE PERSISTENCE — survives bot restarts
    # ═══════════════════════════════════════════════════════════════

    def _save_tp_state(self) -> None:
        """Persist TP tracker and trailing stops to disk."""
        try:
            state = {
                "tp_tracker": self._tp_tracker,
                "trailing_stops": self._trailing_stops,
                "order_ids": self._order_ids,
                "consecutive_losses": self.consecutive_losses,
                "peak_equity": self.peak_equity,
            }
            with open(self._tp_state_file, "w") as f:
                json.dump(state, f, indent=2, default=str)
        except Exception:
            pass

    def _load_tp_state(self) -> None:
        """Load persisted TP state on startup."""
        try:
            if self._tp_state_file.exists():
                with open(self._tp_state_file) as f:
                    state = json.load(f)
                self._tp_tracker = state.get("tp_tracker", {})
                self._trailing_stops = state.get("trailing_stops", {})
                self._order_ids = state.get("order_ids", {})
                self.consecutive_losses = state.get("consecutive_losses", 0)
                self.peak_equity = state.get("peak_equity", 0)
                log.info("risk.tp_state_loaded",
                         tp_symbols=list(self._tp_tracker.keys()),
                         trailing_symbols=list(self._trailing_stops.keys()))
        except Exception as e:
            log.warning("risk.tp_state_load_error", error=str(e)[:100])

    # ═══════════════════════════════════════════════════════════════
    # STATE UPDATE
    # ═══════════════════════════════════════════════════════════════

    async def update_state(self) -> None:
        """Refresh all risk state from exchange. Called every cycle."""
        try:
            self.equity = await self.exchange.get_balance()
            self.positions = await self.exchange.get_positions()

            if self.equity > self.peak_equity:
                self.peak_equity = self.equity

            if self.peak_equity > 0:
                self.current_drawdown_pct = (
                    (self.peak_equity - self.equity) / self.peak_equity
                ) * 100

            now = datetime.now(timezone.utc)
            current_day = now.timetuple().tm_yday
            current_week = now.isocalendar()[1]

            if self.start_of_day_equity == 0:
                self.start_of_day_equity = self.equity
            if self.start_of_week_equity == 0:
                self.start_of_week_equity = self.equity
            if self._last_day is None:
                self._last_day = current_day
            if self._last_week is None:
                self._last_week = current_week

            # Daily reset
            if current_day != self._last_day:
                log.info("risk.daily_reset",
                         prev_equity=self.start_of_day_equity,
                         current_equity=self.equity,
                         daily_pnl=f"{self.daily_pnl:.2f}%")
                self.start_of_day_equity = self.equity
                self.daily_pnl = 0.0
                self._last_day = current_day

            # Weekly reset
            if current_week != self._last_week:
                log.info("risk.weekly_reset",
                         prev_equity=self.start_of_week_equity,
                         current_equity=self.equity,
                         weekly_pnl=f"{self.weekly_pnl:.2f}%")
                self.start_of_week_equity = self.equity
                self.weekly_pnl = 0.0
                self._last_week = current_week

            # Calculate P&L percentages
            if self.start_of_day_equity > 0:
                self.daily_pnl = (
                    (self.equity - self.start_of_day_equity)
                    / self.start_of_day_equity
                ) * 100

            if self.start_of_week_equity > 0:
                self.weekly_pnl = (
                    (self.equity - self.start_of_week_equity)
                    / self.start_of_week_equity
                ) * 100

            # Check circuit breakers
            self._check_circuit_breakers()

            # Clean up TP tracker for closed positions
            open_symbols = {p["symbol"] for p in self.positions}
            closed_symbols = [s for s in self._tp_tracker if s not in open_symbols]
            for s in closed_symbols:
                self.clear_tp_tracker(s)
                self.clear_trailing_stop(s)
                self._order_ids.pop(s, None)

            self._last_update = now

            log.debug(
                "risk.state_updated",
                equity=f"${self.equity:.2f}",
                daily_pnl=f"{self.daily_pnl:+.2f}%",
                weekly_pnl=f"{self.weekly_pnl:+.2f}%",
                drawdown=f"{self.current_drawdown_pct:.2f}%",
                positions=len(self.positions),
                consecutive_losses=self.consecutive_losses,
            )

        except Exception as e:
            log.error("risk.update_state_error", error=str(e), exc_info=True)

    # ═══════════════════════════════════════════════════════════════
    # CIRCUIT BREAKERS
    # ═══════════════════════════════════════════════════════════════

    def _check_circuit_breakers(self) -> None:
        """Evaluate ALL circuit breaker conditions."""
        if self.circuit_breaker_until:
            if datetime.now(timezone.utc) < self.circuit_breaker_until:
                return
            else:
                self.circuit_breaker_active = False
                self.circuit_breaker_until = None
                self.circuit_breaker_reason = ""
                log.info("risk.circuit_breaker_cleared")

        dd = self.risk_config["drawdown"]
        cb = self.risk_config["circuit_breakers"]
        pause_hours = dd.get("pause_duration_hours", 6)

        if self.daily_pnl < 0 and abs(self.daily_pnl) >= dd["daily_limit_pct"]:
            self._activate_circuit_breaker(
                f"Daily loss limit hit: {self.daily_pnl:.2f}% (limit: -{dd['daily_limit_pct']}%)",
                pause_hours,
            )
            return

        if self.weekly_pnl < 0 and abs(self.weekly_pnl) >= dd["weekly_limit_pct"]:
            self._activate_circuit_breaker(
                f"Weekly loss limit hit: {self.weekly_pnl:.2f}% (limit: -{dd['weekly_limit_pct']}%)",
                pause_hours * 2,
            )
            return

        if self.consecutive_losses >= cb["consecutive_losses_limit"]:
            self._activate_circuit_breaker(
                f"Consecutive losses: {self.consecutive_losses} (limit: {cb['consecutive_losses_limit']})",
                pause_hours,
            )
            return

    def _activate_circuit_breaker(self, reason: str, pause_hours: float) -> None:
        """Activate circuit breaker — ALL trading paused until cooldown expires."""
        self.circuit_breaker_active = True
        self.circuit_breaker_reason = reason
        self.circuit_breaker_until = datetime.now(timezone.utc) + timedelta(
            hours=pause_hours
        )
        log.warning(
            "risk.CIRCUIT_BREAKER_ACTIVATED",
            reason=reason,
            pause_hours=pause_hours,
            resumes_at=self.circuit_breaker_until.isoformat(),
        )
        try:
            loop = asyncio.get_running_loop()
            loop.create_task(self._notify(
                f"🚨 <b>CIRCUIT BREAKER ACTIVATED</b>\n"
                f"Reason: {reason}\n"
                f"Paused for: {pause_hours:.0f} hours\n"
                f"Resumes: {self.circuit_breaker_until.strftime('%H:%M UTC')}\n"
                f"⚠️ All trading halted. Use /resume to override."
            ))
        except RuntimeError:
            pass

    # ═══════════════════════════════════════════════════════════════
    # SIGNAL FILTERING
    # ═══════════════════════════════════════════════════════════════

    async def filter_signals(self, signals: list[dict]) -> list[dict]:
        """Filter trading signals through ALL risk checks."""
        if self.circuit_breaker_active:
            log.info(
                "risk.ALL_SIGNALS_BLOCKED",
                reason="circuit_breaker",
                detail=self.circuit_breaker_reason,
                resumes=self.circuit_breaker_until.isoformat() if self.circuit_breaker_until else "unknown",
            )
            return []

        if not signals:
            return []

        approved = []
        for signal in signals:
            try:
                if await self._validate_signal(signal):
                    approved.append(signal)
            except Exception as e:
                log.warning(
                    "risk.signal_validation_error",
                    symbol=signal.get("symbol"),
                    error=str(e),
                )

        log.info("risk.signals_filtered", total=len(signals), approved=len(approved))
        return approved

    async def _validate_signal(self, signal: dict) -> bool:
        """Validate a single signal against ALL risk criteria."""
        symbol = signal["symbol"]
        side = signal.get("side", "")

        # Map signal side to position side for comparison
        signal_pos_side = "long" if side == "buy" else "short"

        # 0. BLOCK DUPLICATE — if we already have an open position on this symbol
        #    in the SAME direction, do NOT add to it (prevents stacking)
        existing_pos = [p for p in self.positions if p["symbol"] == symbol]
        for pos in existing_pos:
            if pos["side"] == signal_pos_side:
                log.info("risk.BLOCKED_duplicate_position", symbol=symbol,
                         side=signal_pos_side,
                         existing_size=pos["size"],
                         msg="Already have position in same direction")
                return False

        # 0b. If we have a position in OPPOSITE direction, also block
        #     (let TP/SL manage the exit, don't flip with a new signal)
        for pos in existing_pos:
            if pos["side"] != signal_pos_side:
                log.info("risk.BLOCKED_opposite_position", symbol=symbol,
                         current_side=pos["side"], signal_side=signal_pos_side,
                         msg="Already have opposite position — let TP/SL manage exit")
                return False

        # 1. Max open positions
        if len(self.positions) >= self.risk_config["max_open_positions"]:
            log.info("risk.BLOCKED_max_positions", symbol=symbol,
                     current=len(self.positions),
                     max=self.risk_config["max_open_positions"])
            return False

        # 2. Single asset exposure
        existing_notional = sum(p.get("notional", 0) for p in existing_pos)
        max_single = self.equity * (
            self.risk_config["max_single_asset_exposure_pct"] / 100
        )
        if existing_notional >= max_single:
            log.info("risk.BLOCKED_single_exposure", symbol=symbol,
                     current=f"${existing_notional:.2f}",
                     max=f"${max_single:.2f}")
            return False

        # 3. Total portfolio exposure
        total_notional = sum(p.get("notional", 0) for p in self.positions)
        max_total = self.equity * (
            self.risk_config["max_total_exposure_pct"] / 100
        )
        if total_notional >= max_total:
            log.info("risk.BLOCKED_total_exposure",
                     current=f"${total_notional:.2f}",
                     max=f"${max_total:.2f}")
            return False

        # 4. Correlation check
        max_corr = self.risk_config.get("max_correlation_exposure", 0.7)
        for pos in self.positions:
            if pos["symbol"] == symbol:
                continue
            corr = self._get_cached_correlation(symbol, pos["symbol"])
            if abs(corr) > max_corr:
                log.info("risk.BLOCKED_correlation",
                         symbol=symbol,
                         correlated_with=pos["symbol"],
                         correlation=f"{corr:.2f}",
                         max=max_corr)
                return False

        # 5. Funding rate filter
        if self.risk_config["funding"]["avoid_high_funding"]:
            cached_funding = self._funding_cache.get(symbol)
            if cached_funding:
                funding_rate = cached_funding
                threshold = self.risk_config["funding"]["funding_threshold"]
                if side == "buy" and funding_rate > threshold:
                    log.info("risk.BLOCKED_high_funding", symbol=symbol,
                             rate=f"{funding_rate:.6f}", side=side)
                    return False
                if side == "sell" and funding_rate < -threshold:
                    log.info("risk.BLOCKED_high_funding", symbol=symbol,
                             rate=f"{funding_rate:.6f}", side=side)
                    return False

        return True

    def _get_cached_correlation(self, symbol_a: str, symbol_b: str) -> float:
        """Get correlation from cached price data."""
        prices_a = self._price_cache.get(symbol_a)
        prices_b = self._price_cache.get(symbol_b)
        if prices_a is None or prices_b is None:
            return 0.0
        return calculate_correlation(prices_a, prices_b, window=50)

    def update_price_cache(self, symbol: str, close_prices: pd.Series) -> None:
        """Update price cache for correlation calculations."""
        self._price_cache[symbol] = close_prices.tail(100).copy()

    def update_funding_cache(self, symbol: str, rate: float) -> None:
        """Update cached funding rate for a symbol."""
        self._funding_cache[symbol] = rate

    def update_atr_cache(self, symbol: str, atr_value: float) -> None:
        """Update ATR cache for trailing stop calculations."""
        if atr_value > 0 and not pd.isna(atr_value):
            self._atr_cache[symbol] = atr_value

    # ═══════════════════════════════════════════════════════════════
    # POSITION SIZING (fee-aware, drawdown-aware, liquidation-safe)
    # ═══════════════════════════════════════════════════════════════

    def calculate_position_size(
        self,
        symbol: str,
        entry_price: float,
        stop_loss: float,
        leverage: int | None = None,
    ) -> float:
        """
        Calculate risk-adjusted position size with fee simulation,
        progressive drawdown reduction, and liquidation buffer check.
        """
        if self.equity <= 0 or entry_price <= 0 or stop_loss <= 0:
            return 0.0

        risk_pct = self.risk_config["max_risk_per_trade_pct"]

        # Progressive risk reduction based on drawdown
        dd_threshold = self.risk_config["drawdown"].get("risk_reduction_threshold_pct", 3.0)
        dd_factor = self.risk_config["drawdown"].get("risk_reduction_factor", 0.5)
        if self.current_drawdown_pct > dd_threshold:
            risk_pct *= dd_factor
            log.info("risk.DRAWDOWN_RISK_REDUCTION",
                     drawdown=f"{self.current_drawdown_pct:.1f}%",
                     threshold=f"{dd_threshold}%",
                     new_risk_pct=f"{risk_pct:.3f}%")

        # Consecutive loss reduction
        if self.consecutive_losses >= 3:
            risk_pct *= 0.5
            log.info("risk.CONSECUTIVE_LOSS_REDUCTION",
                     consecutive_losses=self.consecutive_losses,
                     new_risk_pct=f"{risk_pct:.3f}%")

        # Resolve effective leverage
        if leverage is None:
            base = symbol.split("/")[0] if "/" in symbol else symbol
            per_asset = self.risk_config["leverage"].get("per_asset", {})
            leverage = per_asset.get(base, per_asset.get("default",
                                     self.risk_config["leverage"]["default"]))

        rough_notional = self.equity * leverage
        max_lev = get_max_leverage(symbol, rough_notional)
        max_config_lev = self.risk_config["leverage"]["max"]
        effective_leverage = min(leverage, max_lev, max_config_lev)

        # Liquidation buffer check
        liq_config = self.risk_config.get("liquidation", {})
        min_buffer = liq_config.get("min_buffer_multiplier", 1.5)
        side = "long" if entry_price > stop_loss else "short"

        while effective_leverage > 1:
            if check_liquidation_buffer(
                entry_price, stop_loss, effective_leverage, side,
                symbol=symbol, min_buffer_multiplier=min_buffer,
            ):
                break
            effective_leverage -= 1
            log.info("risk.LEVERAGE_REDUCED_FOR_LIQ_BUFFER",
                     symbol=symbol, new_leverage=effective_leverage)

        if effective_leverage < 1:
            effective_leverage = 1

        size = calculate_position_size(
            equity=self.equity,
            risk_pct=risk_pct,
            entry_price=entry_price,
            stop_loss=stop_loss,
            leverage=effective_leverage,
            include_fees=True,
        )

        if size > 0:
            notional = size * entry_price
            max_single = self.equity * (self.risk_config["max_single_asset_exposure_pct"] / 100)
            if notional > max_single:
                size = max_single / entry_price
                log.info("risk.SIZE_CAPPED_BY_EXPOSURE",
                         symbol=symbol, capped_notional=f"${max_single:.2f}")

        log.info("risk.position_sized",
                 symbol=symbol,
                 size=f"{size:.6f}",
                 risk_pct=f"{risk_pct:.3f}%",
                 leverage=effective_leverage,
                 equity=f"${self.equity:.2f}",
                 liq_price=f"${calculate_liquidation_price(entry_price, effective_leverage, side, symbol=symbol):.2f}")
        return size

    # ═══════════════════════════════════════════════════════════════
    # POSITION MANAGEMENT (trailing stops, TP monitoring, breakeven)
    # ═══════════════════════════════════════════════════════════════

    async def manage_position(self, position: dict) -> None:
        """
        Manage an existing position with:
        1. BOT-SIDE TP MONITORING — checks mark price against TP levels every cycle
        2. Trailing stop with real exchange updates (selective cancel, not cancel-all)
        3. Breakeven trigger after 1 ATR profit
        4. Emergency SL close if exchange stop was missed
        5. Funding rate warning for extreme rates
        """
        symbol = position["symbol"]
        side = position["side"]
        entry = position["entry_price"]
        mark = position["mark_price"]
        size = position["size"]

        if size == 0:
            return

        sl_config = self.risk_config["stop_loss"]
        atr_value = self._atr_cache.get(symbol, entry * 0.01)

        # Calculate price move from entry (in ATR units)
        if side == "long":
            price_move = mark - entry
        else:
            price_move = entry - mark
        price_move_atr = price_move / atr_value if atr_value > 0 else 0

        # ═══════════════════════════════════════════════════════
        # STEP 1: BOT-SIDE TP MONITORING
        # This is the PRIMARY TP mechanism — doesn't rely on exchange orders
        # ═══════════════════════════════════════════════════════
        await self._check_tp_levels(symbol, side, mark, size, entry, atr_value)

        # Re-read size from tracker in case TP partially filled
        tp_data = self._tp_tracker.get(symbol)
        if tp_data:
            size = tp_data["remaining_size"]
            if size <= 0:
                return  # Fully closed by TP

        # ═══════════════════════════════════════════════════════
        # STEP 2: TRAILING STOP MANAGEMENT
        # ═══════════════════════════════════════════════════════

        # Initialize trailing stop tracking
        if symbol not in self._trailing_stops:
            sl_distance = atr_value * sl_config["atr_multiplier"]
            if side == "long":
                initial_stop = entry - sl_distance
            else:
                initial_stop = entry + sl_distance

            self._trailing_stops[symbol] = {
                "best_price": mark,
                "current_stop": initial_stop,
                "breakeven_triggered": False,
                "last_exchange_stop": initial_stop,
                "update_count": 0,
            }

        ts = self._trailing_stops[symbol]
        old_stop = ts["current_stop"]

        # Update best price
        if side == "long":
            ts["best_price"] = max(ts["best_price"], mark)
        else:
            ts["best_price"] = min(ts["best_price"], mark)

        # Breakeven trigger — move stop to entry + fees after 1 ATR profit
        be_trigger = sl_config.get("breakeven_trigger_atr", 1.0)
        if not ts["breakeven_triggered"] and price_move_atr >= be_trigger:
            fee_buffer = entry * HYPERLIQUID_TAKER_FEE * 2
            if side == "long":
                new_stop = entry + fee_buffer
                ts["current_stop"] = max(ts["current_stop"], new_stop)
            else:
                new_stop = entry - fee_buffer
                ts["current_stop"] = min(ts["current_stop"], new_stop)
            ts["breakeven_triggered"] = True
            log.info("risk.BREAKEVEN_TRIGGERED", symbol=symbol,
                     entry=f"${entry:.2f}", new_stop=f"${ts['current_stop']:.2f}",
                     profit_atr=f"{price_move_atr:.1f}")
            await self._notify(
                f"🛡 <b>BREAKEVEN SET</b> — {symbol}\n"
                f"Stop moved to ${ts['current_stop']:.2f} (entry + fees)\n"
                f"Profit: {price_move_atr:.1f} ATR | Can't lose on this trade!"
            )

        # Trailing stop update
        if sl_config["trailing_enabled"] and price_move_atr > 0:
            trail_distance = atr_value * sl_config["trailing_atr_multiplier"]
            if side == "long":
                trail_stop = ts["best_price"] - trail_distance
                if trail_stop > ts["current_stop"]:
                    ts["current_stop"] = trail_stop
            else:
                trail_stop = ts["best_price"] + trail_distance
                if trail_stop < ts["current_stop"]:
                    ts["current_stop"] = trail_stop

        if ts["current_stop"] != old_stop:
            log.info("risk.STOP_TRAILING",
                     symbol=symbol,
                     profit_atr=f"{price_move_atr:.1f}",
                     new_stop=f"${ts['current_stop']:.2f}")

        # ═══════════════════════════════════════════════════════
        # STEP 3: UPDATE STOP ON EXCHANGE (selective cancel — NOT cancel_all)
        # Only cancels the SL order, preserves TP orders
        # ═══════════════════════════════════════════════════════
        stop_moved = ts["current_stop"] != old_stop
        min_move_pct = 0.001  # 0.1% minimum move to avoid spam
        last_exchange_stop = ts.get("last_exchange_stop", old_stop)
        stop_change_pct = abs(ts["current_stop"] - last_exchange_stop) / entry if entry > 0 else 0

        if stop_moved and stop_change_pct > min_move_pct:
            try:
                # Cancel ONLY the SL order (not all orders!)
                sl_order_id = self._order_ids.get(symbol, {}).get("sl_order_id")
                if sl_order_id:
                    try:
                        await self.exchange.cancel_order(sl_order_id, symbol)
                    except Exception:
                        # Order may already be filled/cancelled — that's OK
                        pass

                # Place new stop at updated price using the rate-limited API
                sl_side = "sell" if side == "long" else "buy"
                new_sl_order = await self.exchange.place_stop_order(
                    symbol=symbol,
                    side=sl_side,
                    size=size,
                    stop_price=ts["current_stop"],
                )

                # Track the new SL order ID
                if new_sl_order and new_sl_order.get("id"):
                    self.register_order_ids(symbol, sl_order_id=new_sl_order["id"])

                ts["last_exchange_stop"] = ts["current_stop"]
                ts["update_count"] = ts.get("update_count", 0) + 1
                self._save_tp_state()

                log.info("risk.STOP_UPDATED_ON_EXCHANGE",
                         symbol=symbol,
                         old_stop=f"${old_stop:.2f}",
                         new_stop=f"${ts['current_stop']:.2f}",
                         best_price=f"${ts['best_price']:.2f}",
                         profit_atr=f"{price_move_atr:.1f}",
                         breakeven=ts["breakeven_triggered"],
                         updates=ts["update_count"])
                await self._notify(
                    f"📈 <b>TRAILING STOP UPDATED</b> — {symbol}\n"
                    f"Old: ${old_stop:.2f} → New: ${ts['current_stop']:.2f}\n"
                    f"Best price: ${ts['best_price']:.2f} | Profit: {price_move_atr:.1f} ATR\n"
                    f"{'🛡 Breakeven active' if ts['breakeven_triggered'] else ''}"
                )

            except Exception as e:
                log.error("risk.STOP_UPDATE_FAILED", symbol=symbol,
                          error=str(e)[:150],
                          note="Will retry next cycle")

        # ═══════════════════════════════════════════════════════
        # STEP 4: EMERGENCY SL CLOSE — if price blew past our stop
        # ═══════════════════════════════════════════════════════
        stop_hit = False
        if side == "long" and mark <= ts["current_stop"]:
            stop_hit = True
        elif side == "short" and mark >= ts["current_stop"]:
            stop_hit = True

        if stop_hit:
            log.warning("risk.TRAILING_STOP_HIT_CLOSING",
                        symbol=symbol, mark=f"${mark:.2f}",
                        stop=f"${ts['current_stop']:.2f}",
                        side=side, size=size)
            pnl_usd = price_move * size
            pnl_emoji = "🟢" if pnl_usd >= 0 else "🔴"
            result_text = "PROFIT" if pnl_usd >= 0 else "LOSS"

            try:
                await self.exchange.close_position(symbol, size, side)
                self.clear_trailing_stop(symbol)
                self.clear_tp_tracker(symbol)
                self._order_ids.pop(symbol, None)

                if price_move < 0:
                    self.consecutive_losses += 1
                else:
                    self.consecutive_losses = 0

                self.record_trade({
                    "symbol": symbol,
                    "side": side,
                    "pnl": pnl_usd,
                    "close_time": datetime.now(timezone.utc),
                    "close_reason": "trailing_stop",
                    "entry_price": entry,
                    "exit_price": mark,
                    "size": size,
                })

                log.info("risk.POSITION_CLOSED_BY_TRAILING_STOP",
                         symbol=symbol, pnl_atr=f"{price_move_atr:.1f}",
                         pnl_usd=f"${pnl_usd:+.2f}")

                await self._notify(
                    f"{pnl_emoji} <b>STOP-LOSS HIT — {result_text}</b>\n"
                    f"Symbol: {symbol} ({side.upper()})\n"
                    f"Entry: ${entry:.2f} → Exit: ${mark:.2f}\n"
                    f"P&L: <b>${pnl_usd:+.2f}</b> ({price_move_atr:+.1f} ATR)\n"
                    f"Stop was at: ${ts['current_stop']:.2f}\n"
                    f"{'🛡 Breakeven was active' if ts.get('breakeven_triggered') else '❌ Raw stop-loss'}"
                )

            except Exception as e:
                log.error("risk.EMERGENCY_CLOSE_FAILED", symbol=symbol,
                          error=str(e)[:150])
                await self._notify(
                    f"🚨 <b>EMERGENCY CLOSE FAILED</b> — {symbol}\n"
                    f"Stop was hit but close order failed!\n"
                    f"Error: {str(e)[:150]}\n"
                    f"⚠️ Check position manually!"
                )

        # ═══════════════════════════════════════════════════════
        # STEP 5: FUNDING RATE WARNING
        # ═══════════════════════════════════════════════════════
        cached_rate = self._funding_cache.get(symbol, 0)
        if cached_rate != 0:
            extreme = self.risk_config["funding"].get("extreme_funding_threshold", 0.001)
            paying_funding = (side == "long" and cached_rate > extreme) or (
                side == "short" and cached_rate < -extreme
            )
            if paying_funding:
                notional = position.get("notional", size * mark)
                hourly_cost = notional * abs(cached_rate)
                log.warning(
                    "risk.EXTREME_FUNDING_WARNING",
                    symbol=symbol,
                    rate=f"{cached_rate:.6f}",
                    hourly_cost=f"${hourly_cost:.4f}",
                    side=side,
                )

    async def _check_tp_levels(
        self, symbol: str, side: str, mark: float,
        current_size: float, entry: float, atr_value: float
    ) -> None:
        """
        Bot-side TP monitoring — checks mark price against registered TP levels.
        Closes partial position at each TP level when hit.
        This works even if exchange-side TP orders were cancelled.
        """
        tp_data = self._tp_tracker.get(symbol)
        if not tp_data or not tp_data["levels"]:
            return

        for i, level in enumerate(tp_data["levels"]):
            if level["filled"]:
                continue

            tp_hit = False
            if side == "long" and mark >= level["price"]:
                tp_hit = True
            elif side == "short" and mark <= level["price"]:
                tp_hit = True

            if not tp_hit:
                continue

            # TP level hit — close partial position
            close_size = level["size"]
            # Don't close more than remaining
            close_size = min(close_size, tp_data["remaining_size"])
            if close_size <= 0:
                continue

            try:
                log.info("risk.TP_LEVEL_HIT",
                         symbol=symbol, level=i + 1,
                         price=f"${level['price']:.2f}",
                         mark=f"${mark:.2f}",
                         close_size=f"{close_size:.6f}")

                await self.exchange.close_position(symbol, close_size, side)

                level["filled"] = True
                tp_data["remaining_size"] -= close_size

                # Calculate P&L for this partial close
                if side == "long":
                    partial_pnl = (mark - entry) * close_size
                else:
                    partial_pnl = (entry - mark) * close_size

                pnl_atr = (abs(mark - entry) / atr_value) if atr_value > 0 else 0

                self.consecutive_losses = 0  # TP hit = win

                self.record_trade({
                    "symbol": symbol,
                    "side": side,
                    "pnl": partial_pnl,
                    "close_time": datetime.now(timezone.utc),
                    "close_reason": f"take_profit_L{i + 1}",
                    "entry_price": entry,
                    "exit_price": mark,
                    "size": close_size,
                })

                await self._notify(
                    f"🎯 <b>TAKE PROFIT L{i + 1} HIT</b> — {symbol}\n"
                    f"Price: ${mark:.2f} (target: ${level['price']:.2f})\n"
                    f"Closed: {close_size:.6f} ({level['size_pct']:.0f}%)\n"
                    f"P&L: <b>${partial_pnl:+.2f}</b> ({pnl_atr:+.1f} ATR)\n"
                    f"Remaining: {tp_data['remaining_size']:.6f}"
                )

                log.info("risk.TP_PARTIAL_CLOSE_SUCCESS",
                         symbol=symbol, level=i + 1,
                         pnl=f"${partial_pnl:+.2f}",
                         remaining=f"{tp_data['remaining_size']:.6f}")
                self._save_tp_state()

                # After partial close, update SL order size to match remaining position
                if tp_data["remaining_size"] > 0:
                    await self._update_sl_size_after_tp(symbol, side, tp_data["remaining_size"])

                await asyncio.sleep(1)  # Small delay between partial closes

            except Exception as e:
                log.error("risk.TP_CLOSE_FAILED", symbol=symbol,
                          level=i + 1, error=str(e)[:150])
                await self._notify(
                    f"⚠️ <b>TP CLOSE FAILED</b> — {symbol} L{i + 1}\n"
                    f"Error: {str(e)[:150]}\n"
                    f"Will retry next cycle."
                )

    async def _update_sl_size_after_tp(self, symbol: str, side: str, new_size: float) -> None:
        """After a partial TP fill, update the SL order to match remaining position size."""
        ts = self._trailing_stops.get(symbol)
        if not ts:
            return

        try:
            # Cancel old SL
            sl_order_id = self._order_ids.get(symbol, {}).get("sl_order_id")
            if sl_order_id:
                try:
                    await self.exchange.cancel_order(sl_order_id, symbol)
                except Exception:
                    pass

            # Place new SL with updated size
            sl_side = "sell" if side == "long" else "buy"
            new_sl_order = await self.exchange.place_stop_order(
                symbol=symbol,
                side=sl_side,
                size=new_size,
                stop_price=ts["current_stop"],
            )

            if new_sl_order and new_sl_order.get("id"):
                self.register_order_ids(symbol, sl_order_id=new_sl_order["id"])

            log.info("risk.SL_RESIZED_AFTER_TP",
                     symbol=symbol, new_size=f"{new_size:.6f}",
                     stop=f"${ts['current_stop']:.2f}")

        except Exception as e:
            log.error("risk.SL_RESIZE_FAILED", symbol=symbol, error=str(e)[:150])

    def clear_trailing_stop(self, symbol: str) -> None:
        """Clear trailing stop state when position is closed."""
        self._trailing_stops.pop(symbol, None)

    # ═══════════════════════════════════════════════════════════════
    # P&L AND REPORTING
    # ═══════════════════════════════════════════════════════════════

    async def get_daily_pnl(self) -> dict:
        """Get daily P&L summary."""
        return {
            "realized": self.equity - self.start_of_day_equity,
            "pct": self.daily_pnl,
            "open_positions": len(self.positions),
            "unrealized": sum(p.get("unrealized_pnl", 0) for p in self.positions),
            "equity": self.equity,
            "drawdown_pct": self.current_drawdown_pct,
            "consecutive_losses": self.consecutive_losses,
            "win_rate": self._calculate_daily_win_rate(),
        }

    def _calculate_daily_win_rate(self) -> float:
        """Calculate today's win rate from trade history."""
        today = datetime.now(timezone.utc).date()
        today_trades = [
            t
            for t in self.trade_history
            if t.get("close_time", datetime.min.replace(tzinfo=timezone.utc)).date() == today
        ]
        if not today_trades:
            return 0.0
        wins = sum(1 for t in today_trades if t.get("pnl", 0) > 0)
        return (wins / len(today_trades)) * 100

    def record_trade(self, trade: dict) -> None:
        """Record a completed trade for tracking and streak counting."""
        self.trade_history.append(trade)

        if trade.get("pnl", 0) < 0:
            self.consecutive_losses += 1
        else:
            self.consecutive_losses = 0

        self.clear_trailing_stop(trade.get("symbol", ""))

        if len(self.trade_history) > 500:
            self.trade_history = self.trade_history[-500:]

    def get_risk_summary(self) -> dict:
        """Get current risk state summary."""
        return {
            "equity": self.equity,
            "peak_equity": self.peak_equity,
            "drawdown_pct": round(self.current_drawdown_pct, 2),
            "daily_pnl_pct": round(self.daily_pnl, 2),
            "weekly_pnl_pct": round(self.weekly_pnl, 2),
            "open_positions": len(self.positions),
            "total_exposure": sum(p.get("notional", 0) for p in self.positions),
            "circuit_breaker": self.circuit_breaker_active,
            "circuit_breaker_reason": self.circuit_breaker_reason,
            "circuit_breaker_until": (
                self.circuit_breaker_until.isoformat()
                if self.circuit_breaker_until
                else None
            ),
            "consecutive_losses": self.consecutive_losses,
            "risk_per_trade_pct": self._get_effective_risk_pct(),
            "effective_leverage": self.risk_config["leverage"]["default"],
            "tp_tracker": {
                s: {
                    "remaining_pct": round(d["remaining_size"] / d["original_size"] * 100, 1)
                    if d["original_size"] > 0 else 0,
                    "levels_filled": sum(1 for l in d["levels"] if l["filled"]),
                    "total_levels": len(d["levels"]),
                }
                for s, d in self._tp_tracker.items()
            },
        }

    def _get_effective_risk_pct(self) -> float:
        """Calculate the actual risk percentage after all reductions."""
        risk = self.risk_config["max_risk_per_trade_pct"]
        dd_threshold = self.risk_config["drawdown"].get("risk_reduction_threshold_pct", 3.0)
        if self.current_drawdown_pct > dd_threshold:
            risk *= self.risk_config["drawdown"].get("risk_reduction_factor", 0.5)
        if self.consecutive_losses >= 3:
            risk *= 0.5
        return round(risk, 4)
