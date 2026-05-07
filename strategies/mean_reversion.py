"""
Strategy 2: Mean Reversion / Scalping
======================================
Bollinger Bands + RSI + orderbook imbalance + funding arbitrage.
Trades bounces from BB extremes on 1m/5m with tight risk management.
"""

import pandas as pd
import pandas_ta as ta
import numpy as np
import structlog

from strategies.base_strategy import BaseStrategy
from utils.helpers import calculate_atr

log = structlog.get_logger()


class MeanReversionStrategy(BaseStrategy):
    """
    Mean reversion scalper exploiting short-term dislocations.

    Logic:
    1. Price touches/breaks outer Bollinger Band
    2. RSI confirms oversold/overbought
    3. Orderbook imbalance supports reversal direction
    4. Optional: exploit extreme funding rates
    """

    def __init__(self, config: dict, exchange, risk_manager):
        super().__init__("mean_reversion", config, exchange, risk_manager)

        self.bb_period = self.params.get("bb_period", 20)
        self.bb_std = self.params.get("bb_std", 2.0)
        self.rsi_period = self.params.get("rsi_period", 14)
        self.rsi_oversold = self.params.get("rsi_oversold", 30)
        self.rsi_overbought = self.params.get("rsi_overbought", 70)
        self.ob_imbalance_threshold = self.params.get("orderbook_imbalance_threshold", 0.6)
        self.funding_arb_threshold = self.params.get("funding_arb_threshold", 0.001)

    async def analyze(self, symbol: str, market_data: dict[str, pd.DataFrame]) -> dict | None:
        """Generate mean reversion signal."""
        if not self.enabled:
            return None

        tf = self.config["timeframes"]["primary"]  # 5m
        df = market_data.get(tf)
        if df is None or len(df) < self.bb_period + 20:
            return None

        close = df["close"]
        current_price = float(close.iloc[-1])

        # Bollinger Bands
        bb = ta.bbands(close, length=self.bb_period, std=self.bb_std)
        if bb is None or bb.empty:
            return None

        # pandas_ta BB column names vary by version — find them dynamically
        bb_upper_col = None
        bb_lower_col = None
        bb_mid_col = None
        for col in bb.columns:
            if col.startswith("BBU"):
                bb_upper_col = col
            elif col.startswith("BBL"):
                bb_lower_col = col
            elif col.startswith("BBM"):
                bb_mid_col = col

        if not bb_upper_col or not bb_lower_col or not bb_mid_col:
            return None

        bb_upper = float(bb[bb_upper_col].iloc[-1])
        bb_lower = float(bb[bb_lower_col].iloc[-1])
        bb_mid = float(bb[bb_mid_col].iloc[-1])

        if pd.isna(bb_upper) or pd.isna(bb_lower):
            return None

        # RSI
        rsi = ta.rsi(close, length=self.rsi_period)
        if rsi is None:
            return None
        rsi_value = float(rsi.iloc[-1]) if not pd.isna(rsi.iloc[-1]) else 50.0

        # BB width for regime check (avoid trading in narrow BBs = low vol)
        bb_width = (bb_upper - bb_lower) / bb_mid if bb_mid > 0 else 0
        if bb_width < 0.002:  # Only skip in extremely narrow BBs
            return None

        # Determine signal
        signal_direction = 0

        # Oversold bounce: price near lower BB + RSI leaning oversold
        if current_price <= bb_lower * 1.01 and rsi_value < self.rsi_oversold:
            signal_direction = 1  # Long

        # Overbought rejection: price near upper BB + RSI leaning overbought
        elif current_price >= bb_upper * 0.99 and rsi_value > self.rsi_overbought:
            signal_direction = -1  # Short

        # Strong RSI alone (very extreme) even without BB touch
        elif rsi_value < 25:
            signal_direction = 1
        elif rsi_value > 75:
            signal_direction = -1

        if signal_direction == 0:
            return None

        side = "buy" if signal_direction == 1 else "sell"

        # ATR for stop-loss
        atr = calculate_atr(df)
        atr_value = float(atr.iloc[-1]) if not atr.empty and not pd.isna(atr.iloc[-1]) else current_price * 0.005

        # Tight stops for mean reversion (1.5 ATR), with minimum floor
        sl_mult = 1.5
        min_sl_pct = self.config["risk"]["stop_loss"].get("min_sl_pct", 0.4) / 100
        sl_distance = max(atr_value * sl_mult, current_price * min_sl_pct)
        if side == "buy":
            stop_loss = current_price - sl_distance
        else:
            stop_loss = current_price + sl_distance

        # Target: BB midline (mean), with minimum floor
        min_tp_pct = self.config["risk"]["take_profit"].get("min_tp_pct", 0.5) / 100
        min_tp_dist = current_price * min_tp_pct
        # Ensure BB mid target is far enough from entry
        if side == "buy":
            bb_mid_adj = max(bb_mid, current_price + min_tp_dist)
        else:
            bb_mid_adj = min(bb_mid, current_price - min_tp_dist)

        tp_levels = [
            {"price": bb_mid_adj, "size_pct": 70},
        ]
        # If strong signal, add target at opposite BB
        if rsi_value < 20 or rsi_value > 80:
            opposite_bb = bb_upper if side == "buy" else bb_lower
            tp_levels.append({"price": opposite_bb, "size_pct": 30})
        else:
            tp_levels[0]["size_pct"] = 100

        # Confidence
        rsi_extremity = abs(rsi_value - 50) / 50  # 0 to 1
        bb_touch = 1.0 if (current_price <= bb_lower or current_price >= bb_upper) else 0.7
        confidence = min(0.2 + rsi_extremity * 0.4 + bb_touch * 0.3, 1.0)

        log.info("strategy.mean_reversion.signal", symbol=symbol, side=side,
                  rsi=f"{rsi_value:.1f}", bb_width=f"{bb_width:.4f}",
                  confidence=f"{confidence:.2f}")

        return self._create_signal(
            symbol=symbol,
            side=side,
            entry_price=current_price,
            stop_loss=stop_loss,
            confidence=confidence,
            take_profit_levels=tp_levels,
            metadata={"rsi": rsi_value, "bb_width": bb_width, "bb_mid": bb_mid},
        )
