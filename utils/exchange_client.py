"""
Unified Exchange Client for Hyperliquid.
Uses synchronous CCXT in asyncio thread executor for Windows reliability.
Includes: rate limiting, retry with exponential backoff, symbol validation,
SL/TP order tracking, and selective order cancellation.

TP FIX: All take-profit orders use tpsl='tp' so Hyperliquid triggers them
when price moves IN FAVOR (not against like stop-loss).
"""

import os
import asyncio
import functools
import time
import random
from typing import Any

import ccxt
import structlog

log = structlog.get_logger()


class RateLimiter:
    """
    Token-bucket rate limiter for Hyperliquid REST API.
    Hyperliquid allows ~1200 requests/min. We self-impose a configurable limit.
    """
    def __init__(self, requests_per_minute: int = 120):
        self.min_interval = 60.0 / requests_per_minute
        self._last_request_time = 0.0
        self._lock = asyncio.Lock()
        self._backoff_until = 0.0

    async def acquire(self):
        """Wait until we're allowed to make another request."""
        async with self._lock:
            now = time.monotonic()

            if now < self._backoff_until:
                wait = self._backoff_until - now
                log.debug("rate_limiter.backoff_wait", seconds=f"{wait:.1f}")
                await asyncio.sleep(wait)
                now = time.monotonic()

            elapsed = now - self._last_request_time
            if elapsed < self.min_interval:
                wait = self.min_interval - elapsed
                await asyncio.sleep(wait)

            self._last_request_time = time.monotonic()

    def report_429(self):
        """Called when we get a 429 response — triggers longer backoff."""
        backoff = 30 + random.uniform(0, 30)
        self._backoff_until = time.monotonic() + backoff
        log.warning("rate_limiter.429_backoff", seconds=f"{backoff:.0f}")


async def _run_sync(func, *args, **kwargs):
    """Run a synchronous function in the thread executor."""
    loop = asyncio.get_running_loop()
    return await loop.run_in_executor(None, functools.partial(func, *args, **kwargs))


class ExchangeClient:
    """
    Async-compatible Hyperliquid client using sync CCXT.
    Features: rate limiting, retry with backoff, symbol validation,
    SL/TP order ID tracking for selective cancellation.
    """

    def __init__(self, config: dict):
        self.config = config
        self.network = config["general"]["network"]
        self.exchange: ccxt.hyperliquid | None = None
        self._connected = False
        self._markets_loaded = False
        self._valid_symbols: set[str] = set()

        rpm = config.get("exchange", {}).get("requests_per_minute", 120)
        self._rate_limiter = RateLimiter(rpm)
        self._max_retries = config.get("exchange", {}).get("max_retries", 5)
        self._retry_delay = config.get("exchange", {}).get("retry_delay_ms", 2000) / 1000

        # Track leverage per symbol to avoid redundant set_leverage calls
        self._leverage_cache: dict[str, int] = {}

    async def connect(self) -> None:
        """Initialize exchange connection."""
        wallet = os.getenv("HYPERLIQUID_WALLET_ADDRESS", "")
        private_key = os.getenv("HYPERLIQUID_PRIVATE_KEY", "")

        if not wallet or not private_key:
            raise ValueError("HYPERLIQUID_WALLET_ADDRESS and HYPERLIQUID_PRIVATE_KEY must be set in .env")

        is_testnet = self.network == "testnet"

        self.exchange = ccxt.hyperliquid({
            "walletAddress": wallet,
            "privateKey": private_key,
            "enableRateLimit": True,
            "rateLimit": 200,
            "options": {
                "defaultSlippage": 0.05,
            },
        })
        if is_testnet:
            self.exchange.set_sandbox_mode(True)

        await _run_sync(self.exchange.load_markets)
        self._markets_loaded = True
        self._connected = True
        self._valid_symbols = set(self.exchange.markets.keys())

        log.info("exchange.connected", network=self.network,
                 markets=len(self.exchange.markets))

    def validate_symbols(self, symbols: list[str]) -> list[str]:
        """Validate symbols against exchange markets. Remove invalid ones."""
        valid = []
        invalid = []
        for s in symbols:
            if s in self._valid_symbols:
                valid.append(s)
            else:
                invalid.append(s)

        if invalid:
            log.warning("exchange.invalid_symbols_removed", invalid=invalid)

        log.info("exchange.symbols_validated", valid=len(valid), invalid=len(invalid))
        return valid

    async def _api_call(self, func, *args, **kwargs):
        """
        Make an API call with rate limiting and retry with exponential backoff.
        This is the SINGLE gateway for ALL REST API calls.
        """
        last_error = None
        for attempt in range(self._max_retries):
            await self._rate_limiter.acquire()
            try:
                result = await _run_sync(func, *args, **kwargs)
                return result
            except ccxt.RateLimitExceeded as e:
                self._rate_limiter.report_429()
                last_error = e
                log.warning("exchange.rate_limited", attempt=attempt + 1)
            except ccxt.NetworkError as e:
                last_error = e
                delay = self._retry_delay * (2 ** attempt) + random.uniform(0, 1)
                log.warning("exchange.network_error", attempt=attempt + 1, delay=f"{delay:.1f}s")
                await asyncio.sleep(delay)
            except ccxt.ExchangeError as e:
                raise
            except Exception as e:
                last_error = e
                delay = self._retry_delay * (2 ** attempt) + random.uniform(0, 1)
                log.warning("exchange.error", attempt=attempt + 1, error=str(e)[:100], delay=f"{delay:.1f}s")
                await asyncio.sleep(delay)

        raise last_error or Exception("Max retries exceeded")

    async def disconnect(self) -> None:
        self.exchange = None
        self._connected = False
        log.info("exchange.disconnected")

    async def ping(self) -> bool:
        try:
            if self.exchange:
                await self._api_call(self.exchange.fetch_time)
                return True
        except Exception:
            return False
        return False

    # ─── Market Data ──────────────────────────────────────────────

    async def fetch_ohlcv(self, symbol: str, timeframe: str, limit: int = 500) -> list:
        if self.exchange:
            return await self._api_call(self.exchange.fetch_ohlcv, symbol, timeframe, None, limit)
        raise ConnectionError("No exchange client")

    async def fetch_orderbook(self, symbol: str, limit: int = 10) -> dict:
        if self.exchange:
            return await self._api_call(self.exchange.fetch_order_book, symbol, limit)
        raise ConnectionError("No exchange client")

    async def fetch_ticker(self, symbol: str) -> dict:
        if self.exchange:
            return await self._api_call(self.exchange.fetch_ticker, symbol)
        raise ConnectionError("No exchange client")

    async def get_funding_rate(self, symbol: str) -> dict | None:
        try:
            if self.exchange:
                funding = await self._api_call(self.exchange.fetch_funding_rate, symbol)
                return {
                    "symbol": symbol,
                    "rate": funding.get("fundingRate", 0),
                    "timestamp": funding.get("fundingTimestamp"),
                    "next_timestamp": funding.get("fundingDatetime"),
                }
        except Exception as e:
            log.warning("exchange.funding_rate_error", symbol=symbol, error=str(e)[:80])
        return None

    # ─── Account & Positions ──────────────────────────────────────

    async def get_balance(self) -> float:
        if self.exchange:
            balance = await self._api_call(self.exchange.fetch_balance)
            return float(balance.get("total", {}).get("USDC", 0))
        raise ConnectionError("No exchange client")

    async def get_positions(self) -> list[dict]:
        if self.exchange:
            positions = await self._api_call(self.exchange.fetch_positions)
            result = []
            for p in positions:
                try:
                    contracts = abs(float(p.get("contracts", 0) or 0))
                    if contracts == 0:
                        continue
                    result.append({
                        "symbol": p["symbol"],
                        "side": "long" if p.get("side") == "long" else "short",
                        "size": contracts,
                        "notional": abs(float(p.get("notional", 0) or 0)),
                        "entry_price": float(p.get("entryPrice", 0) or 0),
                        "mark_price": float(p.get("markPrice", 0) or p.get("entryPrice", 0) or 0),
                        "unrealized_pnl": float(p.get("unrealizedPnl", 0) or 0),
                        "leverage": float(p.get("leverage", 1) or 1),
                        "margin_mode": p.get("marginMode", "cross"),
                        "liquidation_price": float(p.get("liquidationPrice", 0) or 0),
                    })
                except (TypeError, ValueError) as e:
                    log.warning("exchange.position_parse_error", symbol=p.get("symbol"), error=str(e)[:60])
            return result
        raise ConnectionError("No exchange client")

    # ─── Order Management ─────────────────────────────────────────

    async def _set_leverage_if_needed(self, leverage: int, symbol: str) -> None:
        """Only set leverage if it changed for this symbol."""
        if self._leverage_cache.get(symbol) == leverage:
            return
        try:
            await self._api_call(self.exchange.set_leverage, leverage, symbol,
                                 {"marginMode": "isolated"})
            self._leverage_cache[symbol] = leverage
        except Exception:
            try:
                await self._api_call(self.exchange.set_leverage, leverage, symbol)
                self._leverage_cache[symbol] = leverage
            except Exception as e:
                log.warning("exchange.set_leverage_error", symbol=symbol,
                            error=str(e)[:80])

    async def place_order(
        self,
        symbol: str,
        side: str,
        size: float,
        order_type: str = "market",
        price: float | None = None,
        leverage: int = 5,
        stop_loss: float | None = None,
        take_profit_levels: list[dict] | None = None,
        reduce_only: bool = False,
    ) -> dict:
        """
        Place an order with optional SL/TP bracket.
        Returns the main order dict. SL/TP order IDs are tracked separately.
        """
        if not self.exchange:
            raise ConnectionError("No exchange client")

        # Only set leverage for position-opening orders
        if not reduce_only:
            await self._set_leverage_if_needed(leverage, symbol)

        params = {}
        if reduce_only:
            params["reduceOnly"] = True

        # Hyperliquid ALWAYS needs a price — even for market orders
        if price is None or price == 0:
            try:
                ticker = await self._api_call(self.exchange.fetch_ticker, symbol)
                price = ticker.get("last") or ticker.get("close") or ticker.get("bid") or ticker.get("ask")
            except Exception:
                pass
            if not price:
                try:
                    ohlcv = await self._api_call(self.exchange.fetch_ohlcv, symbol, "1m", None, 1)
                    if ohlcv:
                        price = ohlcv[-1][4]
                except Exception:
                    pass
            if not price:
                raise ValueError(f"Cannot get price for {symbol}")
            log.info("exchange.price_fetched", symbol=symbol, price=price)

        # Place main order as limit at current price (fills immediately on HL)
        order = await self._api_call(
            self.exchange.create_order,
            symbol, "limit", side, size, price, params,
        )

        log.info("exchange.order_placed", order_id=order.get("id"),
                 symbol=symbol, side=side, size=size, type=order_type)

        # Place stop-loss (only for new positions, not reduce-only)
        sl_order_id = None
        if stop_loss and not reduce_only:
            sl_side = "sell" if side == "buy" else "buy"
            try:
                sl_order = await self._api_call(
                    self.exchange.create_order,
                    symbol, "stop", sl_side, size, stop_loss,
                    {"stopPrice": stop_loss, "reduceOnly": True,
                     "triggerType": "mark", "tpsl": "sl"},
                )
                sl_order_id = sl_order.get("id")
                log.info("exchange.sl_placed", symbol=symbol, price=stop_loss,
                         order_id=sl_order_id)
            except Exception as e:
                log.error("exchange.sl_error", symbol=symbol, error=str(e)[:100])

        # Place take-profit levels as trigger orders
        # CRITICAL: tpsl='tp' tells Hyperliquid this is a take-profit trigger
        # (fires when price moves IN FAVOR), not a stop-loss trigger
        tp_order_ids = []
        if take_profit_levels and not reduce_only:
            tp_side = "sell" if side == "buy" else "buy"
            for tp in take_profit_levels:
                tp_size = size * (tp["size_pct"] / 100)
                if tp_size <= 0:
                    continue
                try:
                    tp_order = await self._api_call(
                        self.exchange.create_order,
                        symbol, "stop", tp_side, tp_size, tp["price"],
                        {"stopPrice": tp["price"], "reduceOnly": True,
                         "triggerType": "mark", "tpsl": "tp"},
                    )
                    tp_order_ids.append(tp_order.get("id"))
                    log.info("exchange.tp_placed", symbol=symbol,
                             price=tp["price"], size=tp_size,
                             order_id=tp_order.get("id"))
                except Exception as e:
                    log.error("exchange.tp_error", symbol=symbol, error=str(e)[:100])

        # Store order IDs in the returned dict for tracking
        order["_sl_order_id"] = sl_order_id
        order["_tp_order_ids"] = tp_order_ids

        return order

    async def place_stop_order(
        self, symbol: str, side: str, size: float, stop_price: float
    ) -> dict | None:
        """
        Place a stop-loss order through the rate limiter.
        Used by risk_manager for trailing stop updates.
        """
        if not self.exchange:
            return None
        try:
            order = await self._api_call(
                self.exchange.create_order,
                symbol, "stop", side, size, stop_price,
                {"stopPrice": stop_price, "reduceOnly": True,
                 "triggerType": "mark", "tpsl": "sl"},
            )
            log.info("exchange.stop_order_placed", symbol=symbol,
                     price=stop_price, order_id=order.get("id"))
            return order
        except Exception as e:
            log.error("exchange.stop_order_error", symbol=symbol, error=str(e)[:100])
            return None

    async def place_tp_order(
        self, symbol: str, side: str, size: float, tp_price: float
    ) -> dict | None:
        """
        Place a take-profit order through the rate limiter.
        Uses tpsl='tp' so it triggers when price moves IN FAVOR.
        """
        if not self.exchange:
            return None
        try:
            order = await self._api_call(
                self.exchange.create_order,
                symbol, "stop", side, size, tp_price,
                {"stopPrice": tp_price, "reduceOnly": True,
                 "triggerType": "mark", "tpsl": "tp"},
            )
            log.info("exchange.tp_order_placed", symbol=symbol,
                     price=tp_price, size=size, order_id=order.get("id"))
            return order
        except Exception as e:
            log.error("exchange.tp_order_error", symbol=symbol, error=str(e)[:100])
            return None

    async def close_position(self, symbol: str, size: float, side: str) -> dict | None:
        """Close a position with a market order."""
        close_side = "sell" if side == "long" else "buy"
        try:
            return await self.place_order(
                symbol=symbol,
                side=close_side,
                size=size,
                order_type="market",
                reduce_only=True,
            )
        except Exception as e:
            log.error("exchange.close_error", symbol=symbol, error=str(e)[:100])
            return None

    async def cancel_order(self, order_id: str, symbol: str) -> dict:
        if self.exchange:
            return await self._api_call(self.exchange.cancel_order, order_id, symbol)
        raise ConnectionError("No exchange client")

    async def cancel_all_orders(self, symbol: str | None = None) -> int:
        """Cancel all open orders. Returns count of cancelled orders."""
        if not self.exchange:
            return 0
        cancelled = 0
        try:
            if symbol:
                orders = await self._api_call(self.exchange.fetch_open_orders, symbol)
            else:
                orders = await self._api_call(self.exchange.fetch_open_orders)
            for order in orders:
                try:
                    await self._api_call(self.exchange.cancel_order, order["id"], order["symbol"])
                    cancelled += 1
                    log.info("exchange.order_cancelled", order_id=order["id"],
                             symbol=order["symbol"])
                except Exception:
                    pass
                await asyncio.sleep(0.2)
        except Exception as e:
            log.error("exchange.cancel_all_error", error=str(e)[:100])
        return cancelled

    async def get_open_orders(self, symbol: str | None = None) -> list:
        if self.exchange:
            if symbol:
                return await self._api_call(self.exchange.fetch_open_orders, symbol)
            return await self._api_call(self.exchange.fetch_open_orders)
        return []

    # ─── Hyperliquid-Specific ─────────────────────────────────────

    async def get_oracle_price(self, symbol: str) -> float | None:
        try:
            ticker = await self.fetch_ticker(symbol)
            return ticker.get("markPrice") or ticker.get("last")
        except Exception:
            return None

    async def get_open_interest(self, symbol: str) -> float | None:
        try:
            if self.exchange:
                oi = await self._api_call(self.exchange.fetch_open_interest, symbol)
                return float(oi.get("openInterestAmount", 0))
        except Exception:
            pass
        return None

    async def get_market_info(self, symbol: str) -> dict:
        if self.exchange and self._markets_loaded:
            market = self.exchange.market(symbol)
            return {
                "symbol": symbol,
                "tick_size": market.get("precision", {}).get("price"),
                "lot_size": market.get("precision", {}).get("amount"),
                "min_size": market.get("limits", {}).get("amount", {}).get("min"),
                "max_leverage": market.get("limits", {}).get("leverage", {}).get("max", 50),
                "maker_fee": market.get("maker"),
                "taker_fee": market.get("taker"),
            }
        return {}
