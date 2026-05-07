"""Tests for utils/helpers.py — ATR, position sizing, liquidation, leverage."""

import pytest
import pandas as pd
import numpy as np

from utils.helpers import (
    calculate_atr,
    calculate_position_size,
    calculate_liquidation_price,
    check_liquidation_buffer,
    get_max_leverage,
    calculate_correlation,
    round_to_precision,
    round_price,
)


# ─── Fixtures ──────────────────────────────────────────────────────

@pytest.fixture
def sample_ohlcv():
    """Create sample OHLCV DataFrame for testing."""
    np.random.seed(42)
    n = 100
    close = 60000 + np.cumsum(np.random.randn(n) * 100)
    high = close + np.abs(np.random.randn(n) * 50)
    low = close - np.abs(np.random.randn(n) * 50)
    volume = np.abs(np.random.randn(n) * 1000) + 100
    return pd.DataFrame({
        "open": close + np.random.randn(n) * 10,
        "high": high,
        "low": low,
        "close": close,
        "volume": volume,
    })


# ─── ATR Tests ─────────────────────────────────────────────────────

class TestATR:
    def test_atr_returns_series(self, sample_ohlcv):
        atr = calculate_atr(sample_ohlcv)
        assert isinstance(atr, pd.Series)
        assert len(atr) == len(sample_ohlcv)

    def test_atr_positive_values(self, sample_ohlcv):
        atr = calculate_atr(sample_ohlcv)
        valid = atr.dropna()
        assert (valid > 0).all()

    def test_atr_custom_period(self, sample_ohlcv):
        atr7 = calculate_atr(sample_ohlcv, period=7)
        atr21 = calculate_atr(sample_ohlcv, period=21)
        # Shorter period ATR should have fewer NaN values
        assert atr7.dropna().shape[0] > atr21.dropna().shape[0]


# ─── Position Sizing Tests ─────────────────────────────────────────

class TestPositionSizing:
    def test_basic_sizing(self):
        size = calculate_position_size(
            equity=2000, risk_pct=1.0, entry_price=60000,
            stop_loss=59400, leverage=7,
        )
        assert size > 0

    def test_zero_equity(self):
        size = calculate_position_size(
            equity=0, risk_pct=1.0, entry_price=60000,
            stop_loss=59400, leverage=7,
        )
        assert size == 0.0

    def test_zero_stop_distance(self):
        size = calculate_position_size(
            equity=2000, risk_pct=1.0, entry_price=60000,
            stop_loss=60000, leverage=7,
        )
        assert size == 0.0

    def test_fee_reduces_size(self):
        size_with_fees = calculate_position_size(
            equity=2000, risk_pct=1.0, entry_price=60000,
            stop_loss=59400, leverage=7, include_fees=True,
        )
        size_without_fees = calculate_position_size(
            equity=2000, risk_pct=1.0, entry_price=60000,
            stop_loss=59400, leverage=7, include_fees=False,
        )
        assert size_with_fees < size_without_fees

    def test_margin_cap(self):
        # Tiny stop distance should not produce huge position
        size = calculate_position_size(
            equity=200, risk_pct=1.0, entry_price=60000,
            stop_loss=59990, leverage=7,
        )
        notional = size * 60000
        margin = notional / 7
        # Should be capped — margin must not exceed equity
        assert margin <= 200


# ─── Liquidation Tests ─────────────────────────────────────────────

class TestLiquidation:
    def test_long_liq_below_entry(self):
        liq = calculate_liquidation_price(60000, 7, "long", symbol="BTC/USDC:USDC")
        assert liq < 60000

    def test_short_liq_above_entry(self):
        liq = calculate_liquidation_price(60000, 7, "short", symbol="BTC/USDC:USDC")
        assert liq > 60000

    def test_higher_leverage_closer_liq(self):
        liq_5x = calculate_liquidation_price(60000, 5, "long", symbol="BTC/USDC:USDC")
        liq_10x = calculate_liquidation_price(60000, 10, "long", symbol="BTC/USDC:USDC")
        assert liq_10x > liq_5x  # Higher leverage = closer liquidation

    def test_liq_buffer_check(self):
        # With wide stop: buffer should be OK
        result = check_liquidation_buffer(
            entry_price=60000, stop_loss=58000,
            leverage=5, side="long", symbol="BTC/USDC:USDC",
        )
        assert result is True

    def test_liq_buffer_too_tight(self):
        # Use an alt with higher maintenance margin and very wide stop
        # so that liq distance is small relative to stop distance
        result = check_liquidation_buffer(
            entry_price=1.0, stop_loss=0.01,
            leverage=2, side="long", symbol="UNKNOWN/USDC:USDC",
            min_buffer_multiplier=1.5,
        )
        # At 2x leverage with 1% maintenance, liq = 1.0 * (1 - 0.5 + 0.01) = 0.51
        # Stop distance = 0.99, liq distance = 0.49
        # 0.49 < 0.99 * 1.5 = 1.485 → should fail
        assert result is False


# ─── Leverage Tiers ────────────────────────────────────────────────

class TestLeverageTiers:
    def test_btc_small_account(self):
        max_lev = get_max_leverage("BTC/USDC:USDC", 5000)
        assert max_lev == 40

    def test_btc_large_account(self):
        max_lev = get_max_leverage("BTC/USDC:USDC", 2_000_000)
        assert max_lev == 5

    def test_unknown_asset(self):
        max_lev = get_max_leverage("UNKNOWN/USDC:USDC", 1000)
        assert max_lev == 10


# ─── Rounding Tests ───────────────────────────────────────────────

class TestRounding:
    def test_round_to_precision(self):
        assert round_to_precision(0.00123, 0.001) == 0.001
        assert round_to_precision(0.00156, 0.001) == 0.002

    def test_round_price(self):
        assert round_price(60001.3, 0.1) == 60001.3
        assert round_price(60001.35, 1.0) == 60001.0
