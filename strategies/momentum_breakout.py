"""
Strategy 3: Momentum Breakout with Regime Detection
====================================================
Supertrend + Ichimoku cloud + regime classification (LightGBM).
Trades confirmed breakouts with regime-appropriate parameters.
"""

import pandas as pd
import pandas_ta as ta
import numpy as np
import structlog

from strategies.base_strategy import BaseStrategy
from utils.helpers import calculate_atr

log = structlog.get_logger()


class MomentumBreakoutStrategy(BaseStrategy):
    """
    Momentum breakout strategy with market regime awareness.

    Logic:
    1. Detect market regime (trending/ranging/volatile) using simple features
    2. In trending regime: trade Supertrend flips confirmed by Ichimoku
    3. In volatile regime: trade breakouts from compression (squeeze)
    4. In ranging regime: reduce size or skip
    """

    def __init__(self, config: dict, exchange, risk_manager):
        super().__init__("momentum_breakout", config, exchange, risk_manager)

        self.st_period = self.params.get("supertrend_period", 10)
        self.st_multiplier = self.params.get("supertrend_multiplier", 3.0)
        self.tenkan = self.params.get("ichimoku_tenkan", 9)
        self.kijun = self.params.get("ichimoku_kijun", 26)
        self.senkou_b = self.params.get("ichimoku_senkou_b", 52)
        self.regime_model_type = self.params.get("regime_model", "simple")
        self._regime_model = None

    async def analyze(self, symbol: str, market_data: dict[str, pd.DataFrame]) -> dict | None:
        """Generate momentum breakout signal with regime filter."""
        if not self.enabled:
            return None

        tf_primary = self.config["timeframes"]["primary"]   # 5m
        tf_higher = self.config["timeframes"]["higher"]     # 1h

        df = market_data.get(tf_primary)
        df_higher = market_data.get(tf_higher)

        if df is None or len(df) < max(self.senkou_b, 60) + 10:
            return None

        current_price = float(df["close"].iloc[-1])

        # 1. Detect market regime
        regime = self._detect_regime(df)

        if regime == "ranging":
            return None  # Skip in ranging markets

        # 2. Supertrend signal
        st_signal = self._get_supertrend_signal(df)

        # 3. Ichimoku confirmation
        ichimoku_signal = self._get_ichimoku_signal(df)

        # 4. Higher timeframe confirmation
        higher_signal = 0
        if df_higher is not None and len(df_higher) > 30:
            higher_signal = self._get_supertrend_signal(df_higher)

        # Need Supertrend + at least one confirmation
        if st_signal == 0:
            return None

        confirmations = sum(1 for s in [ichimoku_signal, higher_signal] if s == st_signal)
        if confirmations == 0:
            return None

        side = "buy" if st_signal == 1 else "sell"

        # ATR-based stops (wider for breakouts)
        atr = calculate_atr(df)
        atr_value = float(atr.iloc[-1]) if not atr.empty and not pd.isna(atr.iloc[-1]) else current_price * 0.01

        sl_mult = 2.5 if regime == "volatile" else 2.0
        min_sl_pct = self.config["risk"]["stop_loss"].get("min_sl_pct", 0.4) / 100
        sl_distance = max(atr_value * sl_mult, current_price * min_sl_pct)
        if side == "buy":
            stop_loss = current_price - sl_distance
        else:
            stop_loss = current_price + sl_distance

        # Take-profit levels (wider targets for momentum), with minimum floor
        tp_config = self.config["risk"]["take_profit"]["levels"]
        min_tp_pct = self.config["risk"]["take_profit"].get("min_tp_pct", 0.5) / 100
        tp_levels = []
        for tp in tp_config:
            mult = tp["atr_mult"] * (1.2 if regime == "trending" else 1.0)
            tp_distance = max(atr_value * mult, current_price * min_tp_pct * mult / 2.0)
            if side == "buy":
                tp_price = current_price + tp_distance
            else:
                tp_price = current_price - tp_distance
            tp_levels.append({"price": tp_price, "size_pct": tp["pct"]})

        # Confidence based on confirmations and regime
        base_conf = 0.3 + (confirmations * 0.2)
        regime_bonus = 0.15 if regime == "trending" else 0.0
        confidence = min(base_conf + regime_bonus, 1.0)

        log.info("strategy.momentum_breakout.signal", symbol=symbol, side=side,
                  regime=regime, confirmations=confirmations,
                  confidence=f"{confidence:.2f}")

        return self._create_signal(
            symbol=symbol,
            side=side,
            entry_price=current_price,
            stop_loss=stop_loss,
            confidence=confidence,
            take_profit_levels=tp_levels,
            metadata={"regime": regime, "confirmations": confirmations,
                       "st_signal": st_signal, "ichimoku_signal": ichimoku_signal},
        )

    def _detect_regime(self, df: pd.DataFrame) -> str:
        """
        Detect market regime using simple statistical features.

        Returns: "trending", "ranging", or "volatile"
        """
        if len(df) < 50:
            return "ranging"

        close = df["close"].values[-50:]
        returns = np.diff(close) / close[:-1]

        # Volatility (std of returns)
        vol = np.std(returns)

        # Trend strength (directional movement)
        total_move = abs(close[-1] - close[0]) / close[0]
        sum_abs_moves = np.sum(np.abs(np.diff(close))) / close[0]

        efficiency_ratio = total_move / sum_abs_moves if sum_abs_moves > 0 else 0

        # ADX for trend strength
        adx_df = ta.adx(df["high"], df["low"], df["close"], length=14)
        adx_value = 0
        if adx_df is not None and "ADX_14" in adx_df.columns:
            val = adx_df["ADX_14"].iloc[-1]
            adx_value = float(val) if not pd.isna(val) else 0

        # Classification
        if vol > 0.03:  # High volatility threshold
            return "volatile"
        elif adx_value > 25 and efficiency_ratio > 0.3:
            return "trending"
        else:
            return "ranging"

    def _get_supertrend_signal(self, df: pd.DataFrame) -> int:
        """Get Supertrend direction change signal."""
        st = ta.supertrend(df["high"], df["low"], df["close"],
                           length=self.st_period, multiplier=self.st_multiplier)
        if st is None or st.empty:
            return 0

        # Find the direction column
        dir_col = None
        for col in st.columns:
            if "SUPERTd" in col:
                dir_col = col
                break

        if dir_col is None:
            return 0

        current = st[dir_col].iloc[-1]
        prev = st[dir_col].iloc[-2]

        if pd.isna(current) or pd.isna(prev):
            return 0

        # Signal ONLY on direction change (flip) — not on every candle in trend
        if current == 1 and prev == -1:
            return 1  # Bullish flip
        elif current == -1 and prev == 1:
            return -1  # Bearish flip

        return 0

    def _get_ichimoku_signal(self, df: pd.DataFrame) -> int:
        """Get Ichimoku cloud signal."""
        ichi = ta.ichimoku(df["high"], df["low"], df["close"],
                           tenkan=self.tenkan, kijun=self.kijun, senkou=self.senkou_b)
        if ichi is None or len(ichi) < 2:
            return 0

        # ichi returns a tuple of (ichimoku_df, span_df)
        ichi_df = ichi[0] if isinstance(ichi, tuple) else ichi

        if ichi_df is None or ichi_df.empty:
            return 0

        # Find relevant columns
        tenkan_col = None
        kijun_col = None
        for col in ichi_df.columns:
            if "ISA" in col:
                tenkan_col = col  # Senkou Span A
            elif "ISB" in col:
                kijun_col = col  # Senkou Span B

        if tenkan_col is None or kijun_col is None:
            # Try alternative column naming
            for col in ichi_df.columns:
                if "ITS" in col:
                    tenkan_col = col
                elif "IKS" in col:
                    kijun_col = col

        if tenkan_col is None or kijun_col is None:
            return 0

        current_price = float(df["close"].iloc[-1])
        span_a = float(ichi_df[tenkan_col].iloc[-1]) if not pd.isna(ichi_df[tenkan_col].iloc[-1]) else 0
        span_b = float(ichi_df[kijun_col].iloc[-1]) if not pd.isna(ichi_df[kijun_col].iloc[-1]) else 0

        if span_a == 0 or span_b == 0:
            return 0

        cloud_top = max(span_a, span_b)
        cloud_bottom = min(span_a, span_b)

        # Price above cloud = bullish, below = bearish
        if current_price > cloud_top:
            return 1
        elif current_price < cloud_bottom:
            return -1
        return 0  # Inside cloud = neutral
