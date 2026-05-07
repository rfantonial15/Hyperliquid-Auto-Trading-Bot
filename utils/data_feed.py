"""
Data Feed Manager — WebSocket + Smart REST Caching
===================================================
RATE LIMIT SOLUTION: Uses native Hyperliquid WebSocket for real-time
ticker/orderbook data (zero REST calls). Only uses REST for OHLCV
candles with smart caching (higher TFs fetched less frequently).

REST calls per 5-minute cycle:
  - 6 symbols × 1 primary TF = 6 OHLCV calls
  - 6 symbols × 1 higher TF = 6 calls (but only every 12th cycle!)
  - 1 balance + 1 positions = 2 calls
  - Total per cycle: ~8 calls (vs 50+ before)
  - Total per minute: ~1.6 calls (vs 10+ before)

WebSocket provides (zero REST cost):
  - Real-time mid prices for all assets
  - Live orderbook depth for subscribed symbols
  - Funding rate updates
"""

import asyncio
import json
import time
import threading
from datetime import datetime, timezone
from collections import defaultdict

import pandas as pd
import numpy as np
import structlog

log = structlog.get_logger()


class HyperliquidWebSocket:
    """
    Native Hyperliquid WebSocket client running in a background thread.
    Provides real-time data without any REST API calls.

    Subscribes to:
    - allMids: mid prices for ALL assets (1 subscription, covers everything)
    - l2Book: orderbook depth per symbol

    Thread-safe: data is written in WS thread, read from async main thread.
    """

    def __init__(self, ws_url: str, symbols: list[str], orderbook_depth: int = 10):
        self.ws_url = ws_url
        self.symbols = symbols
        self.orderbook_depth = orderbook_depth

        # Thread-safe data stores (written by WS thread, read by main thread)
        self._lock = threading.Lock()
        self._mid_prices: dict[str, float] = {}      # {coin: mid_price}
        self._orderbooks: dict[str, dict] = {}        # {coin: {bids: [], asks: []}}
        self._last_update: float = 0

        # Connection state
        self._running = False
        self._connected = False
        self._thread: threading.Thread | None = None
        self._reconnect_delay = 5
        self._max_reconnects = 50

    def start(self) -> None:
        """Start WebSocket in background thread."""
        if self._running:
            return
        self._running = True
        self._thread = threading.Thread(target=self._run_ws, daemon=True, name="hl-websocket")
        self._thread.start()
        log.info("ws.started", url=self.ws_url, symbols=len(self.symbols))

    def stop(self) -> None:
        """Stop WebSocket thread."""
        self._running = False
        if self._thread:
            self._thread.join(timeout=5)
        log.info("ws.stopped")

    def get_mid_price(self, symbol: str) -> float | None:
        """Get latest mid price for a symbol (thread-safe)."""
        # Convert CCXT symbol to Hyperliquid coin name
        coin = symbol.split("/")[0] if "/" in symbol else symbol
        with self._lock:
            return self._mid_prices.get(coin)

    def get_orderbook(self, symbol: str) -> dict | None:
        """Get latest orderbook for a symbol (thread-safe)."""
        coin = symbol.split("/")[0] if "/" in symbol else symbol
        with self._lock:
            return self._orderbooks.get(coin)

    def get_orderbook_imbalance(self, symbol: str, depth: int = 10) -> float:
        """Calculate orderbook imbalance. Returns -1 (sell) to +1 (buy)."""
        ob = self.get_orderbook(symbol)
        if not ob:
            return 0.0

        bids = ob.get("bids", [])[:depth]
        asks = ob.get("asks", [])[:depth]

        bid_vol = sum(b[1] for b in bids) if bids else 0
        ask_vol = sum(a[1] for a in asks) if asks else 0
        total = bid_vol + ask_vol

        if total == 0:
            return 0.0
        return (bid_vol - ask_vol) / total

    @property
    def is_connected(self) -> bool:
        return self._connected

    def _run_ws(self) -> None:
        """WebSocket event loop (runs in background thread)."""
        import websocket as ws_lib  # websocket-client library

        reconnect_count = 0

        while self._running and reconnect_count < self._max_reconnects:
            try:
                log.info("ws.connecting", attempt=reconnect_count + 1)

                ws = ws_lib.WebSocket()
                ws.connect(self.ws_url, timeout=30)
                self._connected = True
                reconnect_count = 0  # Reset on successful connect

                # Subscribe to allMids (real-time mid prices for ALL coins)
                ws.send(json.dumps({
                    "method": "subscribe",
                    "subscription": {"type": "allMids"}
                }))

                # Subscribe to l2Book for each symbol
                for symbol in self.symbols:
                    coin = symbol.split("/")[0] if "/" in symbol else symbol
                    ws.send(json.dumps({
                        "method": "subscribe",
                        "subscription": {
                            "type": "l2Book",
                            "coin": coin
                        }
                    }))
                    time.sleep(0.1)  # Small delay between subscriptions

                log.info("ws.subscribed", feeds=["allMids", "l2Book"], symbols=len(self.symbols))

                # Message loop
                while self._running:
                    try:
                        ws.settimeout(30)
                        raw = ws.recv()
                        if raw:
                            self._handle_message(json.loads(raw))
                    except ws_lib.WebSocketTimeoutException:
                        # Send ping to keep alive
                        try:
                            ws.ping()
                        except Exception:
                            break
                    except ws_lib.WebSocketConnectionClosedException:
                        log.warning("ws.connection_closed")
                        break
                    except Exception as e:
                        log.warning("ws.recv_error", error=str(e)[:100])
                        break

                ws.close()

            except Exception as e:
                log.warning("ws.connect_error", error=str(e)[:100], attempt=reconnect_count)

            self._connected = False
            reconnect_count += 1

            if self._running:
                delay = min(self._reconnect_delay * (1.5 ** min(reconnect_count, 10)), 60)
                log.info("ws.reconnecting", delay=f"{delay:.0f}s")
                time.sleep(delay)

        self._connected = False
        log.info("ws.thread_exited")

    def _handle_message(self, msg: dict) -> None:
        """Process incoming WebSocket message."""
        channel = msg.get("channel")
        data = msg.get("data")

        if not channel or not data:
            return

        with self._lock:
            if channel == "allMids":
                # data = {"mids": {"BTC": "87234.5", "ETH": "3456.7", ...}}
                mids = data.get("mids", {})
                for coin, price_str in mids.items():
                    try:
                        self._mid_prices[coin] = float(price_str)
                    except (ValueError, TypeError):
                        pass
                self._last_update = time.monotonic()

            elif channel == "l2Book":
                # data = {"coin": "BTC", "levels": [[{px, sz, n}, ...], [{px, sz, n}, ...]]}
                coin = data.get("coin", "")
                levels = data.get("levels", [[], []])

                if len(levels) >= 2:
                    bids = [(float(l["px"]), float(l["sz"])) for l in levels[0][:self.orderbook_depth]]
                    asks = [(float(l["px"]), float(l["sz"])) for l in levels[1][:self.orderbook_depth]]
                    self._orderbooks[coin] = {"bids": bids, "asks": asks, "time": time.monotonic()}


class DataFeed:
    """
    Market data manager with WebSocket + smart REST caching.

    Architecture:
    - WebSocket (background thread): tickers, orderbooks — ZERO REST cost
    - REST (on-demand): OHLCV candles only, with smart caching
    - Higher timeframes fetched less frequently (every 12th cycle for 1h)

    This design keeps REST calls at ~8 per 5-minute cycle.
    """

    def __init__(self, exchange, config: dict):
        self.exchange = exchange
        self.config = config

        # OHLCV cache: {symbol: {timeframe: {"df": DataFrame, "time": float}}}
        self._candle_cache: dict[str, dict[str, dict]] = defaultdict(dict)

        # Funding rate cache: {symbol: {"rate": float, "time": float}}
        self._funding_cache: dict[str, dict] = {}

        # Cycle counter for smart caching
        self._cycle_count = 0

        # Cache config
        cache_cfg = config.get("caching", {})
        self._primary_every = cache_cfg.get("ohlcv_primary_every_cycles", 1)
        self._higher_every = cache_cfg.get("ohlcv_higher_every_cycles", 12)
        self._funding_ttl = cache_cfg.get("funding_cache_seconds", 300)

        # WebSocket feed (initialized in subscribe_all)
        self._ws: HyperliquidWebSocket | None = None
        self._ws_enabled = config.get("websocket", {}).get("enabled", True)

    async def subscribe_all(self, symbols: list[str]) -> None:
        """Initialize data feeds: start WebSocket + prep caches."""
        # Initialize candle cache
        for symbol in symbols:
            self._candle_cache[symbol] = {}

        # Start WebSocket for real-time tickers/orderbooks
        if self._ws_enabled:
            network = self.config["general"]["network"]
            ws_url = self.config["exchange"].get(
                f"{network}_ws",
                "wss://api.hyperliquid-testnet.xyz/ws"
            )

            ob_depth = self.config.get("websocket", {}).get("orderbook_depth", 10)
            self._ws = HyperliquidWebSocket(ws_url, symbols, ob_depth)
            self._ws.start()

            # Wait briefly for WS to connect and get initial data
            await asyncio.sleep(3)

            if self._ws.is_connected:
                log.info("data_feed.ws_connected", symbols=len(symbols))
            else:
                log.warning("data_feed.ws_not_connected_yet", note="will keep trying in background")

        log.info("data_feed.initialized", symbols=symbols,
                 ws_enabled=self._ws_enabled,
                 primary_tf=self.config["timeframes"]["primary"],
                 higher_tf=self.config["timeframes"]["higher"])

    async def get_latest_data(
        self, symbols: list[str], timeframes: dict
    ) -> dict[str, dict]:
        """
        Fetch latest candle data with SMART CACHING.

        - Primary TF (5m): fetched EVERY cycle
        - Higher TF (1h): fetched every 12th cycle (once per hour)
        - This reduces REST calls from 50+ to ~8 per cycle
        """
        self._cycle_count += 1
        result = {}

        primary_tf = timeframes.get("primary", "5m")
        higher_tf = timeframes.get("higher", "1h")

        # Determine which timeframes to fetch THIS cycle
        tfs_to_fetch = [primary_tf]  # Always fetch primary

        if self._cycle_count % self._higher_every == 0 or self._cycle_count == 1:
            tfs_to_fetch.append(higher_tf)
            log.info("data_feed.fetching_higher_tf", tf=higher_tf, cycle=self._cycle_count)

        # Fetch OHLCV sequentially with rate limiting (built into exchange client)
        for symbol in symbols:
            result[symbol] = {}

            for tf in tfs_to_fetch:
                try:
                    await self._fetch_and_cache(symbol, tf)
                except Exception as e:
                    if "429" in str(e):
                        log.warning("data_feed.rate_limited_pausing_30s")
                        await asyncio.sleep(30)
                    else:
                        log.warning("data_feed.ohlcv_error", symbol=symbol, tf=tf, error=str(e)[:80])

                # Small delay between requests (rate limiter handles the rest)
                await asyncio.sleep(0.2)

            # Build result from cache (includes TFs from previous cycles)
            for tf in [primary_tf, higher_tf]:
                cached = self._candle_cache.get(symbol, {}).get(tf)
                if cached and cached.get("df") is not None:
                    result[symbol][tf] = cached["df"]

            # Inject WebSocket mid price as latest mark price for more responsive TP/SL checks
            if self._ws and self._ws.is_connected:
                ws_price = self._ws.get_mid_price(symbol)
                if ws_price and primary_tf in result.get(symbol, {}):
                    df = result[symbol][primary_tf]
                    if len(df) > 0 and ws_price > 0:
                        # Store WS price for risk manager to use
                        result[symbol]["_ws_mid_price"] = ws_price

        log.info("data_feed.cycle_complete", cycle=self._cycle_count,
                 tfs_fetched=tfs_to_fetch,
                 rest_calls=len(symbols) * len(tfs_to_fetch))

        return result

    async def _fetch_and_cache(self, symbol: str, timeframe: str) -> None:
        """Fetch OHLCV data and cache as DataFrame."""
        try:
            raw = await self.exchange.fetch_ohlcv(symbol, timeframe, limit=200)
            if not raw:
                return

            df = pd.DataFrame(raw, columns=["timestamp", "open", "high", "low", "close", "volume"])
            df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms", utc=True)
            df.set_index("timestamp", inplace=True)
            df = df.astype(float)

            self._candle_cache[symbol][timeframe] = {
                "df": df,
                "time": time.monotonic()
            }

        except Exception as e:
            log.warning("data_feed.ohlcv_fetch_error", symbol=symbol,
                        timeframe=timeframe, error=str(e)[:80])

    # ─── WebSocket Data Accessors ────────────────────────────────

    def get_mid_price(self, symbol: str) -> float | None:
        """Get real-time mid price from WebSocket (zero REST cost)."""
        if self._ws and self._ws.is_connected:
            return self._ws.get_mid_price(symbol)
        return None

    def get_orderbook(self, symbol: str) -> dict | None:
        """Get real-time orderbook from WebSocket (zero REST cost)."""
        if self._ws and self._ws.is_connected:
            return self._ws.get_orderbook(symbol)
        return None

    def get_orderbook_imbalance(self, symbol: str, depth: int = 10) -> float:
        """Get orderbook imbalance from WebSocket data."""
        if self._ws and self._ws.is_connected:
            return self._ws.get_orderbook_imbalance(symbol, depth)
        return 0.0

    async def fetch_orderbook_if_needed(self, symbol: str) -> dict | None:
        """Get orderbook — prefer WS, fallback to REST."""
        # Try WebSocket first (zero cost)
        ws_ob = self.get_orderbook(symbol)
        if ws_ob:
            return ws_ob

        # Fallback to REST (costs 1 API call)
        try:
            ob = await self.exchange.fetch_orderbook(symbol, limit=10)
            return ob
        except Exception as e:
            log.warning("data_feed.orderbook_fallback_error", symbol=symbol, error=str(e)[:80])
            return None

    # ─── Funding Rate (cached REST) ──────────────────────────────

    async def get_funding_rate(self, symbol: str) -> dict | None:
        """Get funding rate with 5-minute cache."""
        cached = self._funding_cache.get(symbol)
        if cached:
            age = time.monotonic() - cached.get("_time", 0)
            if age < self._funding_ttl:
                return cached.get("data")

        funding = await self.exchange.get_funding_rate(symbol)
        if funding:
            self._funding_cache[symbol] = {
                "data": funding,
                "_time": time.monotonic()
            }
        return funding

    async def get_ticker_cached(self, symbol: str) -> dict | None:
        """Get ticker — prefer WS mid price, fallback to REST."""
        # Try WebSocket first
        mid = self.get_mid_price(symbol)
        if mid:
            return {"last": mid, "close": mid, "bid": mid, "ask": mid}

        # Fallback to REST
        try:
            return await self.exchange.fetch_ticker(symbol)
        except Exception:
            return None

    # ─── Cleanup ─────────────────────────────────────────────────

    async def unsubscribe_all(self) -> None:
        """Stop WebSocket and clean up caches."""
        if self._ws:
            self._ws.stop()
        self._candle_cache.clear()
        self._funding_cache.clear()
        log.info("data_feed.cleaned_up")
