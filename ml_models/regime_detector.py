"""
Market Regime Detection using LightGBM
========================================
Classifies market into: trending, ranging, volatile regimes.
Used by MomentumBreakoutStrategy for regime-adaptive trading.

Includes training script and inference pipeline.
"""

import pickle
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
import structlog

log = structlog.get_logger()

MODEL_PATH = Path(__file__).parent / "regime_model.pkl"

RegimeType = Literal["trending", "ranging", "volatile"]


class RegimeDetector:
    """
    LightGBM-based market regime classifier.

    Features used:
    - Rolling volatility (multiple windows)
    - ADX (trend strength)
    - Efficiency ratio
    - Volume trend
    - ATR ratio (short/long)
    - RSI standard deviation
    - Bollinger Band width
    """

    def __init__(self):
        self.model = None
        self.feature_names = [
            "volatility_10", "volatility_30", "volatility_60",
            "adx", "efficiency_ratio_20", "efficiency_ratio_50",
            "volume_trend", "atr_ratio",
            "rsi_std_20", "bb_width", "close_vs_sma50",
        ]

    def load_model(self) -> bool:
        """Load pre-trained model from disk."""
        if MODEL_PATH.exists():
            try:
                with open(MODEL_PATH, "rb") as f:
                    self.model = pickle.load(f)
                log.info("regime_detector.model_loaded")
                return True
            except Exception as e:
                log.error("regime_detector.load_error", error=str(e))
        return False

    def predict(self, df: pd.DataFrame) -> RegimeType:
        """
        Predict current market regime.
        Falls back to rule-based detection if model not available.
        """
        if self.model is not None:
            try:
                features = self._extract_features(df)
                if features is not None:
                    pred = self.model.predict(features.values.reshape(1, -1))[0]
                    regime_map = {0: "trending", 1: "ranging", 2: "volatile"}
                    return regime_map.get(pred, "ranging")
            except Exception as e:
                log.warning("regime_detector.predict_error", error=str(e))

        # Fallback: rule-based
        return self._rule_based_regime(df)

    def _extract_features(self, df: pd.DataFrame) -> pd.Series | None:
        """Extract features from the latest data point."""
        import pandas_ta as ta

        if len(df) < 100:
            return None

        close = df["close"]
        returns = close.pct_change()

        features = {}

        # Rolling volatility at different windows
        features["volatility_10"] = returns.iloc[-10:].std()
        features["volatility_30"] = returns.iloc[-30:].std()
        features["volatility_60"] = returns.iloc[-60:].std()

        # ADX
        adx = ta.adx(df["high"], df["low"], close, length=14)
        features["adx"] = float(adx["ADX_14"].iloc[-1]) if adx is not None and "ADX_14" in adx.columns else 20

        # Efficiency ratio
        for window in [20, 50]:
            net = abs(close.iloc[-1] - close.iloc[-window])
            total = close.diff().abs().iloc[-window:].sum()
            features[f"efficiency_ratio_{window}"] = net / total if total > 0 else 0

        # Volume trend
        vol = df["volume"]
        vol_short = vol.iloc[-10:].mean()
        vol_long = vol.iloc[-50:].mean()
        features["volume_trend"] = vol_short / vol_long if vol_long > 0 else 1

        # ATR ratio (short vs long term volatility)
        from utils.helpers import calculate_atr
        atr_short = calculate_atr(df.iloc[-20:], period=10)
        atr_long = calculate_atr(df.iloc[-60:], period=30)
        if not atr_short.empty and not atr_long.empty:
            s = atr_short.iloc[-1]
            l = atr_long.iloc[-1]
            features["atr_ratio"] = s / l if l > 0 and not pd.isna(s) and not pd.isna(l) else 1
        else:
            features["atr_ratio"] = 1

        # RSI standard deviation
        rsi = ta.rsi(close, length=14)
        features["rsi_std_20"] = rsi.iloc[-20:].std() if rsi is not None else 10

        # BB width
        bb = ta.bbands(close, length=20, std=2.0)
        if bb is not None and len(bb.columns) >= 3:
            upper = bb.iloc[-1, 0]
            lower = bb.iloc[-1, 2]
            mid = bb.iloc[-1, 1]
            features["bb_width"] = (upper - lower) / mid if mid > 0 else 0
        else:
            features["bb_width"] = 0.04

        # Price vs SMA50
        sma50 = close.rolling(50).mean().iloc[-1]
        features["close_vs_sma50"] = (close.iloc[-1] / sma50 - 1) if sma50 > 0 else 0

        return pd.Series(features)

    def _rule_based_regime(self, df: pd.DataFrame) -> RegimeType:
        """Simple rule-based regime detection fallback."""
        if len(df) < 50:
            return "ranging"

        import pandas_ta as ta
        close = df["close"]
        returns = close.pct_change()

        # Volatility
        vol = returns.iloc[-30:].std()

        # ADX
        adx = ta.adx(df["high"], df["low"], close, length=14)
        adx_val = 20
        if adx is not None and "ADX_14" in adx.columns:
            v = adx["ADX_14"].iloc[-1]
            adx_val = float(v) if not pd.isna(v) else 20

        # Efficiency ratio
        net = abs(close.iloc[-1] - close.iloc[-30])
        total = close.diff().abs().iloc[-30:].sum()
        eff = net / total if total > 0 else 0

        if vol > 0.025:
            return "volatile"
        elif adx_val > 25 and eff > 0.3:
            return "trending"
        else:
            return "ranging"

    @staticmethod
    def train_model(data: pd.DataFrame, save: bool = True) -> None:
        """
        Train the regime detection model on historical data.

        Labels are generated heuristically:
        - High ADX + high efficiency = trending (0)
        - Low ADX + low vol = ranging (1)
        - High vol = volatile (2)

        Usage:
            from ml_models.regime_detector import RegimeDetector
            RegimeDetector.train_model(historical_df)
        """
        try:
            import lightgbm as lgb
        except ImportError:
            log.error("regime_detector.lightgbm_not_installed",
                       msg="pip install lightgbm")
            return

        import pandas_ta as ta
        from utils.helpers import calculate_atr

        if len(data) < 500:
            log.error("regime_detector.insufficient_data")
            return

        close = data["close"]
        returns = close.pct_change()

        # Generate features
        features_list = []
        labels = []

        for i in range(100, len(data) - 30):
            window = data.iloc[i-100:i]
            close_w = window["close"]
            ret_w = close_w.pct_change()

            f = {}
            f["volatility_10"] = ret_w.iloc[-10:].std()
            f["volatility_30"] = ret_w.iloc[-30:].std()
            f["volatility_60"] = ret_w.std()

            adx = ta.adx(window["high"], window["low"], close_w, length=14)
            f["adx"] = float(adx["ADX_14"].iloc[-1]) if adx is not None and "ADX_14" in adx.columns and not pd.isna(adx["ADX_14"].iloc[-1]) else 20

            for w in [20, 50]:
                if len(close_w) >= w:
                    net = abs(close_w.iloc[-1] - close_w.iloc[-w])
                    total = close_w.diff().abs().iloc[-w:].sum()
                    f[f"efficiency_ratio_{w}"] = net / total if total > 0 else 0
                else:
                    f[f"efficiency_ratio_{w}"] = 0

            vol = window["volume"]
            f["volume_trend"] = vol.iloc[-10:].mean() / vol.iloc[-50:].mean() if vol.iloc[-50:].mean() > 0 else 1

            atr_s = calculate_atr(window.iloc[-20:], 10)
            atr_l = calculate_atr(window, 30)
            if not atr_s.empty and not atr_l.empty:
                s_val = atr_s.iloc[-1]
                l_val = atr_l.iloc[-1]
                f["atr_ratio"] = s_val / l_val if l_val > 0 and not pd.isna(s_val) and not pd.isna(l_val) else 1
            else:
                f["atr_ratio"] = 1

            rsi = ta.rsi(close_w, length=14)
            f["rsi_std_20"] = rsi.iloc[-20:].std() if rsi is not None else 10

            bb = ta.bbands(close_w, length=20, std=2.0)
            if bb is not None and len(bb.columns) >= 3:
                u = bb.iloc[-1, 0]
                l = bb.iloc[-1, 2]
                m = bb.iloc[-1, 1]
                f["bb_width"] = (u - l) / m if m > 0 else 0.04
            else:
                f["bb_width"] = 0.04

            sma50 = close_w.rolling(50).mean().iloc[-1]
            f["close_vs_sma50"] = (close_w.iloc[-1] / sma50 - 1) if not pd.isna(sma50) and sma50 > 0 else 0

            features_list.append(f)

            # Heuristic labels
            vol_30 = f["volatility_30"]
            if vol_30 > 0.025:
                labels.append(2)  # volatile
            elif f["adx"] > 25 and f.get("efficiency_ratio_20", 0) > 0.3:
                labels.append(0)  # trending
            else:
                labels.append(1)  # ranging

        X = pd.DataFrame(features_list)
        y = np.array(labels)

        # Train/test split (80/20)
        split = int(len(X) * 0.8)
        X_train, X_test = X.iloc[:split], X.iloc[split:]
        y_train, y_test = y[:split], y[split:]

        # Train LightGBM
        train_data = lgb.Dataset(X_train, label=y_train)
        test_data = lgb.Dataset(X_test, label=y_test, reference=train_data)

        params = {
            "objective": "multiclass",
            "num_class": 3,
            "metric": "multi_logloss",
            "learning_rate": 0.05,
            "num_leaves": 31,
            "max_depth": 6,
            "min_data_in_leaf": 20,
            "feature_fraction": 0.8,
            "bagging_fraction": 0.8,
            "bagging_freq": 5,
            "verbose": -1,
        }

        model = lgb.train(
            params, train_data,
            num_boost_round=200,
            valid_sets=[test_data],
            callbacks=[lgb.early_stopping(20), lgb.log_evaluation(0)],
        )

        # Evaluate
        y_pred = model.predict(X_test).argmax(axis=1)
        accuracy = (y_pred == y_test).mean()
        log.info("regime_detector.trained", accuracy=f"{accuracy:.2%}",
                  samples=len(X))

        if save:
            with open(MODEL_PATH, "wb") as f:
                pickle.dump(model, f)
            log.info("regime_detector.saved", path=str(MODEL_PATH))
