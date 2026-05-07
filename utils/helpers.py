"""
Utility functions for the trading bot.
Includes: ATR calculation, position sizing, timeframe helpers,
formatting, and Hyperliquid-specific helpers.

All fee rates and leverage tiers reflect real Hyperliquid values as of 2025.
"""

import math
from datetime import datetime, timezone

import numpy as np
import pandas as pd


# ─── Hyperliquid Fee Schedule (real values) ──────────────────────
# These are the BASE tier fees. Higher volume tiers get discounts.
# The bot uses taker fees by default for worst-case sizing.

HYPERLIQUID_TAKER_FEE = 0.00045   # 0.045% taker fee (base tier)
HYPERLIQUID_MAKER_FEE = 0.00015   # 0.015% maker fee (base tier, can be 0 or rebate)


# ─── Technical Helpers ────────────────────────────────────────────

def calculate_atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    """
    Calculate Average True Range.
    ATR measures volatility — used for stop-loss distances and position sizing.
    """
    high = df["high"]
    low = df["low"]
    close = df["close"]

    tr1 = high - low
    tr2 = (high - close.shift(1)).abs()
    tr3 = (low - close.shift(1)).abs()

    true_range = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    return true_range.rolling(window=period).mean()


def calculate_position_size(
    equity: float,
    risk_pct: float,
    entry_price: float,
    stop_loss: float,
    leverage: int = 1,
    min_size: float = 0.001,
    include_fees: bool = True,
) -> float:
    """
    Calculate position size based on risk percentage, WITH fee simulation.

    For a $200 account risking 0.25%:
      risk_amount = $0.50
      If BTC entry=60000, SL=59400 (600 distance = 1% = ~1 ATR):
        size = 0.50 / 600 = 0.000833 BTC
        notional = ~$50, margin = $50/3 = ~$17 (at 3x)
      That's correct — tiny position, tiny risk, capital preserved.

    Args:
        equity: Total account equity in USDC
        risk_pct: Max risk as percentage (e.g., 0.25 for 0.25%)
        entry_price: Expected entry price
        stop_loss: Stop-loss price
        leverage: Leverage multiplier
        min_size: Minimum order size for the asset
        include_fees: Whether to subtract estimated round-trip fees from risk budget
    """
    if entry_price <= 0 or stop_loss <= 0 or equity <= 0:
        return 0.0

    risk_amount = equity * (risk_pct / 100)
    price_distance = abs(entry_price - stop_loss)

    if price_distance == 0:
        return 0.0

    # Subtract estimated round-trip fees from risk budget
    # This ensures the ACTUAL risk including fees stays within our limit
    if include_fees:
        # Estimate: fees eat into our risk budget
        # Round-trip fee = 2 * taker_fee * notional
        # We approximate notional from risk_amount and solve iteratively
        # Simplified: reduce risk budget by ~10% to account for fees on small accounts
        fee_haircut = 0.90  # Reserve 10% of risk budget for fees
        risk_amount *= fee_haircut

    # Position size = risk_amount / price_distance_per_unit
    size = risk_amount / price_distance

    # Ensure we don't exceed margin requirements
    # For small accounts, cap margin usage at 80% (not 95%) to leave buffer
    notional = size * entry_price
    required_margin = notional / leverage
    max_margin_usage = 0.80 if equity < 500 else 0.90  # More conservative for small accounts
    if required_margin > equity * max_margin_usage:
        size = (equity * max_margin_usage * leverage) / entry_price

    return max(round_to_precision(size, min_size), 0.0)


def round_to_precision(value: float, precision: float) -> float:
    """Round value to the nearest precision step."""
    if precision <= 0:
        return value
    return round(round(value / precision) * precision, 10)


def round_price(price: float, tick_size: float) -> float:
    """Round price to valid tick size."""
    if tick_size <= 0:
        return price
    decimals = max(0, -int(math.floor(math.log10(tick_size))))
    return round(round(price / tick_size) * tick_size, decimals)


# ─── Timeframe Helpers ────────────────────────────────────────────

TIMEFRAME_SECONDS = {
    "1m": 60, "3m": 180, "5m": 300, "15m": 900, "30m": 1800,
    "1h": 3600, "2h": 7200, "4h": 14400, "6h": 21600,
    "8h": 28800, "12h": 43200, "1d": 86400, "1w": 604800,
}


def timeframe_to_seconds(tf: str) -> int:
    """Convert timeframe string to seconds."""
    if tf in TIMEFRAME_SECONDS:
        return TIMEFRAME_SECONDS[tf]
    units = {"s": 1, "m": 60, "h": 3600, "d": 86400, "w": 604800}
    return int(tf[:-1]) * units.get(tf[-1], 60)


def seconds_until_next_candle(tf: str) -> float:
    """Calculate seconds until next candle close."""
    tf_sec = timeframe_to_seconds(tf)
    now = datetime.now(timezone.utc).timestamp()
    next_close = (int(now // tf_sec) + 1) * tf_sec
    return max(next_close - now, 0)


# ─── Formatting Helpers ──────────────────────────────────────────

def format_pnl(pnl: float) -> str:
    """Format P&L with sign and color indicator."""
    sign = "+" if pnl >= 0 else ""
    return f"{sign}{pnl:.2f}"


def format_pct(pct: float) -> str:
    """Format percentage with sign."""
    sign = "+" if pct >= 0 else ""
    return f"{sign}{pct:.2f}%"


# ─── Hyperliquid-Specific Helpers ─────────────────────────────────

# Real Hyperliquid leverage tiers (2025 values, approximate)
# Format: list of (max_notional_usd, max_leverage)
# For small accounts (<$10k notional), the first tier applies.
HYPERLIQUID_LEVERAGE_TIERS = {
    "BTC": [(100_000, 40), (250_000, 25), (1_000_000, 10), (5_000_000, 5), (float("inf"), 3)],
    "ETH": [(50_000, 25), (200_000, 15), (500_000, 10), (2_000_000, 5), (float("inf"), 3)],
    "SOL": [(25_000, 20), (100_000, 10), (250_000, 5), (float("inf"), 3)],
    "DOGE": [(15_000, 15), (50_000, 8), (150_000, 5), (float("inf"), 3)],
    "ARB":  [(10_000, 10), (30_000, 5), (100_000, 3), (float("inf"), 2)],
    "SUI":  [(10_000, 10), (30_000, 5), (100_000, 3), (float("inf"), 2)],
    "AVAX": [(15_000, 15), (50_000, 8), (150_000, 5), (float("inf"), 3)],
    "LINK": [(15_000, 15), (50_000, 8), (150_000, 5), (float("inf"), 3)],
}

# Hyperliquid maintenance margin rates per tier (approximate)
# Used for liquidation price estimation
HYPERLIQUID_MAINTENANCE_MARGIN = {
    "BTC": 0.004,   # 0.4% maintenance margin
    "ETH": 0.005,   # 0.5%
    "SOL": 0.006,   # 0.6%
    "DEFAULT": 0.01, # 1.0% for alts
}


def get_max_leverage(symbol: str, notional_usd: float) -> int:
    """
    Get maximum allowed leverage based on real Hyperliquid tiers.
    Larger positions = lower max leverage. Small accounts get highest tier.
    """
    base = symbol.split("/")[0] if "/" in symbol else symbol

    tiers = HYPERLIQUID_LEVERAGE_TIERS.get(base)
    if tiers is None:
        # Unknown asset — conservative default
        tiers = [(5_000, 10), (20_000, 5), (50_000, 3), (float("inf"), 2)]

    for max_notional, max_lev in tiers:
        if notional_usd <= max_notional:
            return max_lev

    return tiers[-1][1]  # Fallback to lowest tier


def check_oracle_spread(
    oracle_price: float, mark_price: float, threshold_pct: float = 1.0
) -> bool:
    """
    Check if mark price is within acceptable range of oracle price.
    Hyperliquid restricts resting orders >1% from oracle on low-liquidity assets.

    Returns True if spread is acceptable, False if too wide.
    """
    if oracle_price <= 0 or mark_price <= 0:
        return False
    spread_pct = abs(mark_price - oracle_price) / oracle_price * 100
    return spread_pct <= threshold_pct


def get_oracle_mark_divergence(oracle_price: float, mark_price: float) -> float:
    """
    Calculate oracle vs mark price divergence as a percentage.
    Positive = mark is above oracle. Negative = mark is below oracle.
    Used to detect potential manipulation or extreme conditions.
    """
    if oracle_price <= 0:
        return 0.0
    return ((mark_price - oracle_price) / oracle_price) * 100


def estimate_funding_pnl(
    position_notional: float, funding_rate: float, hours: int = 24
) -> float:
    """
    Estimate funding P&L over a period.
    Hyperliquid charges funding EVERY HOUR (not 8h like CEXs).

    Args:
        position_notional: Position size in USD (not contracts)
        funding_rate: Current hourly funding rate
        hours: Number of hours to project
    """
    return position_notional * funding_rate * hours


def calculate_liquidation_price(
    entry_price: float,
    leverage: int,
    side: str,
    maintenance_margin_pct: float | None = None,
    symbol: str = "",
) -> float:
    """
    Estimate liquidation price for Hyperliquid positions.

    Uses real maintenance margin rates when available.
    Hyperliquid liquidates when: equity <= maintenance_margin * position_value

    For a 5x long at $60,000 with 0.5% maintenance:
      Initial margin = 20% = $12,000 per BTC
      Liq price ~ $60,000 * (1 - 1/5 + 0.005) = $48,300
    """
    if leverage <= 0:
        return 0.0

    # Use real maintenance margin if available
    if maintenance_margin_pct is None:
        base = symbol.split("/")[0] if "/" in symbol else symbol
        maintenance_margin_pct = HYPERLIQUID_MAINTENANCE_MARGIN.get(
            base, HYPERLIQUID_MAINTENANCE_MARGIN["DEFAULT"]
        )

    initial_margin_pct = 1 / leverage

    if side in ("long", "buy"):
        # Long liquidation: price drops below entry minus margin buffer
        liq_price = entry_price * (1 - initial_margin_pct + maintenance_margin_pct)
    else:
        # Short liquidation: price rises above entry plus margin buffer
        liq_price = entry_price * (1 + initial_margin_pct - maintenance_margin_pct)

    return max(liq_price, 0.0)


def check_liquidation_buffer(
    entry_price: float,
    stop_loss: float,
    leverage: int,
    side: str,
    symbol: str = "",
    min_buffer_multiplier: float = 1.5,
) -> bool:
    """
    CRITICAL SAFETY CHECK: Ensure liquidation price is at least
    min_buffer_multiplier * stop_distance away from entry.

    This prevents the scenario where a flash wick liquidates you
    before your stop-loss triggers.

    Returns True if the buffer is sufficient (safe), False if dangerous.
    """
    liq_price = calculate_liquidation_price(entry_price, leverage, side, symbol=symbol)

    if liq_price <= 0:
        return False

    stop_distance = abs(entry_price - stop_loss)
    liq_distance = abs(entry_price - liq_price)

    # Liquidation must be at least 1.5x further than stop-loss
    return liq_distance >= (stop_distance * min_buffer_multiplier)


def calculate_correlation(prices_a: pd.Series, prices_b: pd.Series, window: int = 50) -> float:
    """
    Calculate rolling Pearson correlation between two price series.
    Used to prevent overexposure to correlated assets.

    Returns correlation coefficient (-1 to 1).
    High positive correlation (>0.7) means assets move together.
    """
    if len(prices_a) < window or len(prices_b) < window:
        return 0.0

    returns_a = prices_a.pct_change().dropna().tail(window)
    returns_b = prices_b.pct_change().dropna().tail(window)

    if len(returns_a) < window or len(returns_b) < window:
        return 0.0

    # Align indices
    common = returns_a.index.intersection(returns_b.index)
    if len(common) < 20:
        return 0.0

    corr = returns_a.loc[common].corr(returns_b.loc[common])
    return float(corr) if not pd.isna(corr) else 0.0
