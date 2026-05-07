"""Tests for risk/risk_manager.py — TP tracking, sizing, circuit breakers."""

import pytest
import asyncio
from unittest.mock import AsyncMock, MagicMock

from risk.risk_manager import RiskManager


@pytest.fixture
def config():
    return {
        "general": {"mode": "live", "network": "testnet"},
        "risk": {
            "max_risk_per_trade_pct": 1.0,
            "max_risk_per_trade_pct_high": 1.5,
            "max_open_positions": 6,
            "max_correlation_exposure": 0.75,
            "max_single_asset_exposure_pct": 30.0,
            "max_total_exposure_pct": 200.0,
            "drawdown": {
                "daily_limit_pct": 6.0,
                "weekly_limit_pct": 12.0,
                "monthly_limit_pct": 25.0,
                "pause_duration_hours": 3,
                "risk_reduction_threshold_pct": 3.0,
                "risk_reduction_factor": 0.5,
            },
            "stop_loss": {
                "method": "atr",
                "atr_multiplier": 2.0,
                "fixed_pct": 1.5,
                "trailing_enabled": True,
                "trailing_atr_multiplier": 1.5,
                "breakeven_trigger_atr": 1.0,
            },
            "take_profit": {
                "enabled": True,
                "levels": [
                    {"pct": 40, "atr_mult": 2.0},
                    {"pct": 35, "atr_mult": 3.5},
                    {"pct": 25, "atr_mult": 5.0},
                ],
            },
            "leverage": {
                "default": 7,
                "max": 15,
                "per_asset": {"BTC": 10, "ETH": 10, "default": 7},
                "dynamic_adjustment": True,
            },
            "liquidation": {"min_buffer_multiplier": 1.5},
            "circuit_breakers": {
                "max_spread_pct": 0.5,
                "min_liquidity_usd": 10000,
                "max_funding_rate": 0.005,
                "volatility_spike_multiplier": 4.0,
                "oi_cap_buffer_pct": 5.0,
                "consecutive_losses_limit": 5,
                "max_oracle_mark_divergence_pct": 1.0,
            },
            "funding": {
                "avoid_high_funding": True,
                "funding_threshold": 0.0005,
                "exploit_extreme_funding": True,
                "extreme_funding_threshold": 0.001,
            },
            "fees": {"taker": 0.00045, "maker": 0.00015},
        },
    }


@pytest.fixture
def mock_exchange():
    ex = AsyncMock()
    ex.get_balance = AsyncMock(return_value=2000.0)
    ex.get_positions = AsyncMock(return_value=[])
    ex.close_position = AsyncMock(return_value={"id": "test"})
    ex.cancel_order = AsyncMock()
    ex.place_stop_order = AsyncMock(return_value={"id": "sl_001"})
    return ex


@pytest.fixture
def risk_manager(config, mock_exchange):
    return RiskManager(config, mock_exchange)


class TestTPTracking:
    def test_register_tp_levels(self, risk_manager):
        risk_manager.register_tp_levels(
            symbol="BTC/USDC:USDC",
            side="long",
            entry_price=60000,
            size=0.01,
            tp_levels=[
                {"price": 61200, "size_pct": 40},
                {"price": 62100, "size_pct": 35},
                {"price": 63000, "size_pct": 25},
            ],
        )
        tp = risk_manager._tp_tracker["BTC/USDC:USDC"]
        assert tp["original_size"] == 0.01
        assert tp["remaining_size"] == 0.01
        assert len(tp["levels"]) == 3
        assert not tp["levels"][0]["filled"]

    def test_clear_tp_tracker(self, risk_manager):
        risk_manager.register_tp_levels(
            "BTC/USDC:USDC", "long", 60000, 0.01,
            [{"price": 61200, "size_pct": 100}],
        )
        risk_manager.clear_tp_tracker("BTC/USDC:USDC")
        assert "BTC/USDC:USDC" not in risk_manager._tp_tracker


class TestCircuitBreakers:
    def test_daily_loss_triggers_circuit_breaker(self, risk_manager):
        risk_manager.daily_pnl = -7.0  # Over 6% limit
        risk_manager._check_circuit_breakers()
        assert risk_manager.circuit_breaker_active is True
        assert "Daily" in risk_manager.circuit_breaker_reason

    def test_consecutive_losses_trigger(self, risk_manager):
        risk_manager.consecutive_losses = 5
        risk_manager._check_circuit_breakers()
        assert risk_manager.circuit_breaker_active is True

    def test_no_trigger_within_limits(self, risk_manager):
        risk_manager.daily_pnl = -2.0
        risk_manager.consecutive_losses = 2
        risk_manager._check_circuit_breakers()
        assert risk_manager.circuit_breaker_active is False


class TestPositionSizing:
    def test_basic_sizing(self, risk_manager):
        risk_manager.equity = 2000
        size = risk_manager.calculate_position_size(
            "BTC/USDC:USDC", 60000, 58800, leverage=7,
        )
        assert size > 0

    def test_drawdown_reduces_size(self, risk_manager):
        risk_manager.equity = 2000
        risk_manager.current_drawdown_pct = 0

        size_normal = risk_manager.calculate_position_size(
            "BTC/USDC:USDC", 60000, 58800, leverage=7,
        )

        risk_manager.current_drawdown_pct = 5.0  # Over 3% threshold
        size_reduced = risk_manager.calculate_position_size(
            "BTC/USDC:USDC", 60000, 58800, leverage=7,
        )

        assert size_reduced < size_normal

    def test_consecutive_losses_reduce_size(self, risk_manager):
        risk_manager.equity = 2000
        risk_manager.consecutive_losses = 0
        size_normal = risk_manager.calculate_position_size(
            "BTC/USDC:USDC", 60000, 58800, leverage=7,
        )

        risk_manager.consecutive_losses = 4
        size_reduced = risk_manager.calculate_position_size(
            "BTC/USDC:USDC", 60000, 58800, leverage=7,
        )

        assert size_reduced < size_normal


class TestBotSideTPMonitoring:
    """Test that bot-side TP monitoring correctly detects TP hits."""

    @pytest.mark.asyncio
    async def test_long_tp_triggers_when_mark_above_target(self, risk_manager):
        risk_manager.equity = 2000
        risk_manager.register_tp_levels(
            "ETH/USDC:USDC", "buy", 2000, 0.5,
            [{"price": 2200, "size_pct": 40}, {"price": 2400, "size_pct": 60}],
        )
        # Mark price above TP1
        await risk_manager._check_tp_levels(
            "ETH/USDC:USDC", "long", 2250, 0.5, 2000, 100,
        )
        tp = risk_manager._tp_tracker["ETH/USDC:USDC"]
        assert tp["levels"][0]["filled"] is True
        assert tp["levels"][1]["filled"] is False
        assert risk_manager.exchange.close_position.called

    @pytest.mark.asyncio
    async def test_short_tp_triggers_when_mark_below_target(self, risk_manager):
        risk_manager.equity = 2000
        risk_manager.register_tp_levels(
            "BTC/USDC:USDC", "sell", 60000, 0.01,
            [{"price": 58000, "size_pct": 50}, {"price": 56000, "size_pct": 50}],
        )
        await risk_manager._check_tp_levels(
            "BTC/USDC:USDC", "short", 57500, 0.01, 60000, 600,
        )
        tp = risk_manager._tp_tracker["BTC/USDC:USDC"]
        assert tp["levels"][0]["filled"] is True
        assert tp["levels"][1]["filled"] is False

    @pytest.mark.asyncio
    async def test_tp_does_not_trigger_when_price_not_reached(self, risk_manager):
        risk_manager.register_tp_levels(
            "SOL/USDC:USDC", "buy", 100, 10,
            [{"price": 110, "size_pct": 100}],
        )
        await risk_manager._check_tp_levels(
            "SOL/USDC:USDC", "long", 105, 10, 100, 5,
        )
        tp = risk_manager._tp_tracker["SOL/USDC:USDC"]
        assert tp["levels"][0]["filled"] is False
        assert not risk_manager.exchange.close_position.called


class TestTPStatePersistence:
    def test_tp_state_persists_to_disk(self, risk_manager):
        risk_manager.register_tp_levels(
            "BTC/USDC:USDC", "long", 60000, 0.01,
            [{"price": 61200, "size_pct": 100}],
        )
        assert risk_manager._tp_state_file.exists()
        import json
        with open(risk_manager._tp_state_file) as f:
            state = json.load(f)
        assert "BTC/USDC:USDC" in state["tp_tracker"]


class TestRiskSummary:
    def test_summary_includes_tp_tracker(self, risk_manager):
        risk_manager.equity = 2000
        risk_manager.register_tp_levels(
            "BTC/USDC:USDC", "long", 60000, 0.01,
            [{"price": 61200, "size_pct": 100}],
        )
        summary = risk_manager.get_risk_summary()
        assert "tp_tracker" in summary
        assert "BTC/USDC:USDC" in summary["tp_tracker"]
