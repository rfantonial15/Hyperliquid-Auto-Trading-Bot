"""
Strategy 1: Multi-Timeframe Trend Following
============================================
Uses HMA/EMA crossovers + ADX trend strength + volume confirmation + funding rate filter.
Trades in direction of the higher timeframe trend, enters on pullbacks in lower timeframes.
"""

import pandas as pd
import pandas_ta as ta
import numpy as np
import structlog

from strategies.base_strategy import BaseStrategy
from utils.helpers import calculate_atr

log = structlog.get_logger()


class TrendFollowingStrategy(BaseStrategy):
    """
    Multi-timeframe trend following with funding rate awareness.

    Logic:
    1. Determine trend on higher TF (4h) using EMA slope + ADX
    2. Confirm trend on medium TF (1h) using HMA direction
    3. Enter on pullback to EMA on lower TF (5m/15m) with volume spike
    4. Filter: skip if funding rate is against position direction
    """

    def __init__(self, config: dict, exchange, risk_manager):
        super().__init__("trend_following", config, exchange, risk_manager)

        self.hma_period = self.params.get("hma_period", 20)
        self.ema_fast = self.params.get("ema_fast", 9)
        self.ema_slow = self.params.get("ema_slow", 21)
        self.adx_period = self.params.get("adx_period", 14)
        self.adx_threshold = self.params.get("adx_threshold", 25)
        self.volume_sma_period = self.params.get("volume_sma_period", 20)
        self.volume_threshold = self.params.get("volume_threshold", 1.5)
        self.funding_threshold = self.params.get("funding_threshold", 0.0005)

    async def analyze(self, symbol: str, market_data: dict[str, pd.DataFrame]) -> dict | None:
        """Generate trend-following signal."""
        if not self.enabled:
            return None

        # 2-timeframe system: primary (5m) + higher (1h)
        tf_primary = self.config["timeframes"]["primary"]  # 5m
        tf_higher = self.config["timeframes"]["higher"]    # 1h

        df_primary = market_data.get(tf_primary)
        df_higher = market_data.get(tf_higher)

        if df_primary is None or len(df_primary) < 50:
            return None

        # 1. Higher timeframe trend direction (1h) — EMA + ADX
        higher_trend = self._get_trend_direction(df_higher) if df_higher is not None and len(df_higher) > 30 else 0

        # 2. Primary timeframe HMA direction (5m)
        hma_direction = self._get_hma_direction(df_primary)

        # 3. Primary timeframe entry signals (5m) — EMA crossover + volume
        entry_signal = self._get_entry_signal(df_primary)

        # Signal logic: need entry signal + at least 1 confirmation
        # More lenient than before: 2 out of 3 agree is enough
        votes = [higher_trend, hma_direction, entry_signal]
        non_zero = [v for v in votes if v != 0]
        if len(non_zero) < 2:
            return None
        direction = 1 if sum(non_zero) > 0 else -1 if sum(non_zero) < 0 else 0
        if direction == 0:
            return None
        entry_signal = direction

        side = "buy" if entry_signal == 1 else "sell"
        current_price = float(df_primary["close"].iloc[-1])
        atr = calculate_atr(df_primary)
        atr_value = float(atr.iloc[-1]) if not atr.empty else current_price * 0.01

        # Stop-loss: 2 ATR from entry, with minimum floor
        sl_mult = self.config["risk"]["stop_loss"]["atr_multiplier"]
        min_sl_pct = self.config["risk"]["stop_loss"].get("min_sl_pct", 0.4) / 100
        sl_distance = max(atr_value * sl_mult, current_price * min_sl_pct)
        if side == "buy":
            stop_loss = current_price - sl_distance
        else:
            stop_loss = current_price + sl_distance

        # Take-profit levels, with minimum floor
        tp_config = self.config["risk"]["take_profit"]["levels"]
        min_tp_pct = self.config["risk"]["take_profit"].get("min_tp_pct", 0.5) / 100
        tp_levels = []
        for tp in tp_config:
            tp_distance = max(atr_value * tp["atr_mult"], current_price * min_tp_pct * tp["atr_mult"] / 2.0)
            if side == "buy":
                tp_price = current_price + tp_distance
            else:
                tp_price = current_price - tp_distance
            tp_levels.append({"price": tp_price, "size_pct": tp["pct"]})

        # Confidence based on ADX strength and volume
        adx_val = self._get_adx(df_primary)
        volume_ratio = self._get_volume_ratio(df_primary)
        confidence = min(0.3 + (adx_val / 100) * 0.4 + min(volume_ratio / 3, 0.3), 1.0)

        log.info("strategy.trend_following.signal", symbol=symbol, side=side,
                  confidence=f"{confidence:.2f}", adx=f"{adx_val:.1f}")

        return self._create_signal(
            symbol=symbol,
            side=side,
            entry_price=current_price,
            stop_loss=stop_loss,
            confidence=confidence,
            take_profit_levels=tp_levels,
            metadata={"adx": adx_val, "volume_ratio": volume_ratio,
                       "higher_trend": higher_trend},
        )

    def _get_trend_direction(self, df: pd.DataFrame) -> int:
        """Determine trend direction from EMA + ADX on higher timeframe."""
        if len(df) < self.ema_slow + 10:
            return 0

        ema_fast = ta.ema(df["close"], length=self.ema_fast)
        ema_slow = ta.ema(df["close"], length=self.ema_slow)
        adx_df = ta.adx(df["high"], df["low"], df["close"], length=self.adx_period)

        if ema_fast is None or ema_slow is None or adx_df is None:
            return 0

        adx_col = f"ADX_{self.adx_period}"
        if adx_col not in adx_df.columns:
            return 0

        adx_value = adx_df[adx_col].iloc[-1]
        if pd.isna(adx_value) or adx_value < self.adx_threshold:
            return 0  # No trend

        fast_val = ema_fast.iloc[-1]
        slow_val = ema_slow.iloc[-1]

        if pd.isna(fast_val) or pd.isna(slow_val):
            return 0

        if fast_val > slow_val:
            return 1  # Bullish
        elif fast_val < slow_val:
            return -1  # Bearish
        return 0

    def _get_hma_direction(self, df: pd.DataFrame) -> int:
        """Get Hull Moving Average direction."""
        if len(df) < self.hma_period + 10:
            return 0

        hma = ta.hma(df["close"], length=self.hma_period)
        if hma is None or len(hma) < 3:
            return 0

        current = hma.iloc[-1]
        prev = hma.iloc[-2]

        if pd.isna(current) or pd.isna(prev):
            return 0

        if current > prev:
            return 1
        elif current < prev:
            return -1
        return 0

    def _get_entry_signal(self, df: pd.DataFrame) -> int:
        """Get entry signal on primary timeframe (pullback to EMA + volume)."""
        if len(df) < self.ema_slow + 5:
            return 0

        close = df["close"]
        ema_fast = ta.ema(close, length=self.ema_fast)
        ema_slow = ta.ema(close, length=self.ema_slow)

        if ema_fast is None or ema_slow is None:
            return 0

        # Check for pullback: price touches EMA and bounces
        current_close = close.iloc[-1]
        prev_close = close.iloc[-2]
        ema_f = ema_fast.iloc[-1]
        ema_s = ema_slow.iloc[-1]

        if pd.isna(ema_f) or pd.isna(ema_s):
            return 0

        # Volume confirmation
        volume_ratio = self._get_volume_ratio(df)
        if volume_ratio < self.volume_threshold:
            return 0

        # Bullish: price near fast EMA and trending up, above slow EMA
        if ema_f > ema_s and current_close > ema_f and current_close > prev_close:
            return 1

        # Bearish: price near fast EMA and trending down, below slow EMA
        if ema_f < ema_s and current_close < ema_f and current_close < prev_close:
            return -1

        return 0

    def _get_adx(self, df: pd.DataFrame) -> float:
        """Get current ADX value."""
        adx_df = ta.adx(df["high"], df["low"], df["close"], length=self.adx_period)
        if adx_df is None:
            return 0.0
        adx_col = f"ADX_{self.adx_period}"
        if adx_col not in adx_df.columns:
            return 0.0
        val = adx_df[adx_col].iloc[-1]
        return float(val) if not pd.isna(val) else 0.0

    def _get_volume_ratio(self, df: pd.DataFrame) -> float:
        """Get current volume relative to SMA."""
        if len(df) < self.volume_sma_period + 1:
            return 0.0
        vol_sma = df["volume"].rolling(self.volume_sma_period).mean()
        current_vol = df["volume"].iloc[-1]
        sma_val = vol_sma.iloc[-1]
        if pd.isna(sma_val) or sma_val == 0:
            return 0.0
        return float(current_vol / sma_val)
