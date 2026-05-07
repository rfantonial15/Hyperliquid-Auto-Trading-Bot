"""
Master Strategy — Regime-Aware Dynamic Strategy Selector
=========================================================
The "brain" of the bot. Dynamically adjusts strategy weights based on
detected market regime, Hyperliquid-specific signals (funding, OI, oracle
divergence), and weighted confidence scoring.

Regime Detection:
- TRENDING: ADX > 25 + efficiency ratio > 0.3 → favor trend_following + momentum
- RANGING:  ADX < 20 + low efficiency ratio → favor mean_reversion
- VOLATILE: High ATR expansion → widen stops, reduce size
- FUNDING_EXTREME: |funding| > threshold → add funding arb bias

Conflict Resolution:
- Instead of always skipping opposing signals, the regime decides which
  direction/strategy wins when they disagree.
"""

import asyncio
from typing import Any

import numpy as np
import pandas as pd
import pandas_ta as ta
import structlog

from strategies.trend_following import TrendFollowingStrategy
from strategies.mean_reversion import MeanReversionStrategy
from strategies.momentum_breakout import MomentumBreakoutStrategy
from risk.risk_manager import RiskManager
from utils.helpers import calculate_atr

log = structlog.get_logger()


# Regime-based weight multipliers
# Each regime boosts/penalizes certain strategy types
REGIME_WEIGHTS = {
    "trending": {
        "trend_following": 1.5,
        "momentum_breakout": 1.3,
        "mean_reversion": 0.4,
    },
    "ranging": {
        "trend_following": 0.3,
        "momentum_breakout": 0.4,
        "mean_reversion": 1.6,
    },
    "volatile": {
        "trend_following": 0.7,
        "momentum_breakout": 1.2,
        "mean_reversion": 0.5,
    },
    "unknown": {
        "trend_following": 1.0,
        "momentum_breakout": 1.0,
        "mean_reversion": 1.0,
    },
}


class MasterStrategy:
    """
    Dynamically combines sub-strategy signals with regime-based weighting.

    Flow:
    1. Detect market regime per symbol (or global)
    2. Run all enabled sub-strategies concurrently
    3. Apply strategy weight × regime multiplier × confidence
    4. Resolve conflicts intelligently (regime decides winner)
    5. Pass final signals through risk_manager.filter_signals()
    """

    def __init__(self, config: dict, exchange, risk_manager: RiskManager):
        self.config = config
        self.exchange = exchange
        self.risk_manager = risk_manager
        self.active_strategy = config["strategies"]["active_strategy"]

        # Initialize sub-strategies
        self.strategies = {}

        if config["strategies"]["trend_following"].get("enabled", True):
            self.strategies["trend_following"] = TrendFollowingStrategy(
                config, exchange, risk_manager
            )

        if config["strategies"]["mean_reversion"].get("enabled", True):
            self.strategies["mean_reversion"] = MeanReversionStrategy(
                config, exchange, risk_manager
            )

        if config["strategies"]["momentum_breakout"].get("enabled", True):
            self.strategies["momentum_breakout"] = MomentumBreakoutStrategy(
                config, exchange, risk_manager
            )

        # Track regime per symbol for logging and diagnostics
        self._current_regimes: dict[str, str] = {}

        # Funding rate cache reference (populated by risk_manager)
        self._funding_cache: dict[str, float] = {}

        log.info("master_strategy.initialized",
                 strategies=list(self.strategies.keys()),
                 mode=self.active_strategy)

    async def generate_signals(self, market_data: dict[str, dict]) -> list[dict]:
        """
        Generate trading signals from all strategies for all symbols.
        Applies regime-based weighting and intelligent conflict resolution.

        Returns filtered signals ready for execution.
        """
        # Sync funding cache from risk manager
        self._funding_cache = self.risk_manager._funding_cache

        # If using a single strategy, only run that one
        if self.active_strategy != "master" and self.active_strategy in self.strategies:
            strategy = self.strategies[self.active_strategy]
            all_signals = []
            for symbol, data in market_data.items():
                signal = await strategy.analyze(symbol, data)
                if signal:
                    all_signals.append(signal)
            # Still filter through risk manager
            return await self.risk_manager.filter_signals(all_signals)

        # Master mode: detect regime per symbol, then run all strategies concurrently
        # Step 1: Detect regimes
        primary_tf = self.config["timeframes"]["primary"]
        for symbol, data in market_data.items():
            df = data.get(primary_tf)
            if df is not None and len(df) > 50:
                regime = self._detect_regime(df, symbol)
                old_regime = self._current_regimes.get(symbol)
                if old_regime and old_regime != regime:
                    log.info("master_strategy.regime_change",
                             symbol=symbol, old=old_regime, new=regime)
                self._current_regimes[symbol] = regime

        # Step 2: Run all strategies concurrently
        tasks = []
        for symbol, data in market_data.items():
            for name, strategy in self.strategies.items():
                tasks.append(self._run_strategy(name, strategy, symbol, data))

        results = await asyncio.gather(*tasks, return_exceptions=True)

        # Step 3: Collect valid signals
        raw_signals = []
        for result in results:
            if isinstance(result, Exception):
                log.warning("master_strategy.strategy_error", error=str(result))
                continue
            if result is not None:
                raw_signals.append(result)

        # Step 4: Apply weights with regime awareness
        weighted_signals = self._apply_regime_weights(raw_signals)

        # Step 5: Resolve conflicts using regime intelligence
        final_signals = self._resolve_conflicts(weighted_signals)

        # Step 6: Apply funding rate bias
        final_signals = self._apply_funding_bias(final_signals)

        log.info("master_strategy.signals_generated",
                 raw=len(raw_signals), final=len(final_signals),
                 regimes={s: r for s, r in self._current_regimes.items()
                          if s in {sig["symbol"] for sig in final_signals}})

        # Step 7: Filter through risk manager (exposure, correlation, circuit breakers)
        return await self.risk_manager.filter_signals(final_signals)

    async def _run_strategy(
        self, name: str, strategy, symbol: str, data: dict
    ) -> dict | None:
        """Run a single strategy with error handling."""
        try:
            return await strategy.analyze(symbol, data)
        except Exception as e:
            log.error("master_strategy.strategy_error", strategy=name,
                       symbol=symbol, error=str(e), exc_info=True)
            return None

    def _detect_regime(self, df: pd.DataFrame, symbol: str = "") -> str:
        """
        Detect market regime using ADX, efficiency ratio, and ATR expansion.

        Returns: "trending", "ranging", or "volatile"
        """
        if len(df) < 60:
            return "unknown"

        close = df["close"].values[-50:]
        returns = np.diff(close) / close[:-1]

        # Volatility (std of returns)
        vol = np.std(returns)

        # Efficiency ratio: |total move| / sum of |individual moves|
        total_move = abs(close[-1] - close[0]) / close[0]
        sum_abs_moves = np.sum(np.abs(np.diff(close))) / close[0]
        efficiency_ratio = total_move / sum_abs_moves if sum_abs_moves > 0 else 0

        # ADX for trend strength
        adx_value = 0.0
        try:
            adx_df = ta.adx(df["high"], df["low"], df["close"], length=14)
            if adx_df is not None and "ADX_14" in adx_df.columns:
                val = adx_df["ADX_14"].iloc[-1]
                adx_value = float(val) if not pd.isna(val) else 0
        except Exception:
            pass

        # ATR expansion check
        atr = calculate_atr(df, period=14)
        if not atr.empty and len(atr) > 20:
            current_atr = float(atr.iloc[-1]) if not pd.isna(atr.iloc[-1]) else 0
            avg_atr = float(atr.iloc[-20:].mean()) if not pd.isna(atr.iloc[-20:].mean()) else 0
            atr_expansion = current_atr / avg_atr if avg_atr > 0 else 1.0
        else:
            atr_expansion = 1.0

        # Classification with clear thresholds
        if atr_expansion > 2.0 or vol > 0.03:
            return "volatile"
        elif adx_value > 25 and efficiency_ratio > 0.3:
            return "trending"
        elif adx_value < 20 or efficiency_ratio < 0.15:
            return "ranging"
        else:
            return "unknown"

    def _apply_regime_weights(self, signals: list[dict]) -> list[dict]:
        """Apply strategy weights × regime multipliers to signal confidence."""
        for signal in signals:
            strategy_name = signal.get("strategy", "")
            symbol = signal.get("symbol", "")
            regime = self._current_regimes.get(symbol, "unknown")

            # Base strategy weight from config
            base_weight = self.config["strategies"].get(strategy_name, {}).get("weight", 0.33)

            # Regime multiplier
            regime_mult = REGIME_WEIGHTS.get(regime, REGIME_WEIGHTS["unknown"])
            strategy_mult = regime_mult.get(strategy_name, 1.0)

            # Final weighted confidence
            signal["weighted_confidence"] = signal["confidence"] * base_weight * strategy_mult
            signal["metadata"]["regime"] = regime
            signal["metadata"]["regime_multiplier"] = strategy_mult

        return signals

    def _resolve_conflicts(self, signals: list[dict]) -> list[dict]:
        """
        Resolve conflicting signals for the same symbol.
        Instead of always skipping conflicts, let the regime decide.
        """
        by_symbol: dict[str, list[dict]] = {}
        for sig in signals:
            by_symbol.setdefault(sig["symbol"], []).append(sig)

        final = []
        for symbol, symbol_signals in by_symbol.items():
            if len(symbol_signals) == 1:
                final.append(symbol_signals[0])
                continue

            buy_signals = [s for s in symbol_signals if s["side"] == "buy"]
            sell_signals = [s for s in symbol_signals if s["side"] == "sell"]

            if buy_signals and sell_signals:
                # Conflicting directions — regime decides
                regime = self._current_regimes.get(symbol, "unknown")

                if regime == "trending":
                    # In trending regime, go with trend_following or momentum signal
                    trend_signals = [s for s in symbol_signals
                                     if s["strategy"] in ("trend_following", "momentum_breakout")]
                    if trend_signals:
                        best = max(trend_signals, key=lambda s: s.get("weighted_confidence", 0))
                        final.append(best)
                        log.info("master_strategy.conflict_resolved_by_regime",
                                 symbol=symbol, regime=regime, winner=best["strategy"],
                                 side=best["side"])
                        continue

                elif regime == "ranging":
                    # In ranging regime, go with mean reversion
                    mr_signals = [s for s in symbol_signals if s["strategy"] == "mean_reversion"]
                    if mr_signals:
                        best = max(mr_signals, key=lambda s: s.get("weighted_confidence", 0))
                        final.append(best)
                        log.info("master_strategy.conflict_resolved_by_regime",
                                 symbol=symbol, regime=regime, winner=best["strategy"],
                                 side=best["side"])
                        continue

                # If regime doesn't clearly decide, skip (safety first)
                log.info("master_strategy.conflict_skipped", symbol=symbol,
                         buy_count=len(buy_signals), sell_count=len(sell_signals),
                         regime=regime)
                continue

            # All agree on direction — take highest weighted confidence
            best = max(symbol_signals, key=lambda s: s.get("weighted_confidence", 0))

            # Boost confidence when multiple strategies agree
            agreement_bonus = 0.1 * (len(symbol_signals) - 1)
            best["confidence"] = min(best["confidence"] + agreement_bonus, 1.0)
            best["metadata"]["agreement_count"] = len(symbol_signals)
            best["metadata"]["agreeing_strategies"] = [s["strategy"] for s in symbol_signals]

            final.append(best)

        return final

    def _apply_funding_bias(self, signals: list[dict]) -> list[dict]:
        """
        Apply funding rate intelligence to signals.
        - Boost long signals when funding is deeply negative (shorts paying longs)
        - Boost short signals when funding is deeply positive (longs paying shorts)
        - Penalize signals that go against extreme funding
        """
        funding_cfg = self.config["risk"]["funding"]
        threshold = funding_cfg.get("funding_threshold", 0.0005)
        extreme_threshold = funding_cfg.get("extreme_funding_threshold", 0.001)

        for signal in signals:
            symbol = signal["symbol"]
            rate = self._funding_cache.get(symbol, 0)
            if rate == 0:
                continue

            side = signal["side"]

            # Extreme funding — boost signals that exploit it
            if abs(rate) > extreme_threshold:
                if (rate < -extreme_threshold and side == "buy") or \
                   (rate > extreme_threshold and side == "sell"):
                    # Signal aligns with funding arb — boost confidence
                    signal["confidence"] = min(signal["confidence"] + 0.1, 1.0)
                    signal["metadata"]["funding_boost"] = True
                    log.info("master_strategy.funding_boost",
                             symbol=symbol, side=side,
                             rate=f"{rate:.6f}")

        return signals

    def get_regime_summary(self) -> dict:
        """Get current regime for all tracked symbols."""
        return dict(self._current_regimes)
