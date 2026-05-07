"""
Custom Technical Indicators
============================
Supplements pandas_ta with custom indicators specific to crypto perp trading.
Includes: orderbook imbalance, funding rate momentum, volume profile,
regime indicators, and composite scores.
"""

import numpy as np
import pandas as pd
import pandas_ta as ta


def hull_moving_average(series: pd.Series, period: int = 20) -> pd.Series:
    """
    Hull Moving Average — faster and smoother than EMA.
    HMA = WMA(2*WMA(n/2) - WMA(n), sqrt(n))
    """
    half_period = max(int(period / 2), 1)
    sqrt_period = max(int(np.sqrt(period)), 1)

    wma_half = ta.wma(series, length=half_period)
    wma_full = ta.wma(series, length=period)

    if wma_half is None or wma_full is None:
        return pd.Series(np.nan, index=series.index)

    diff = 2 * wma_half - wma_full
    hma = ta.wma(diff, length=sqrt_period)
    return hma if hma is not None else pd.Series(np.nan, index=series.index)


def volume_weighted_rsi(
    close: pd.Series, volume: pd.Series, period: int = 14
) -> pd.Series:
    """RSI weighted by volume — gives more weight to high-volume moves."""
    delta = close.diff()
    vol_delta = delta * volume

    gain = vol_delta.where(vol_delta > 0, 0.0)
    loss = -vol_delta.where(vol_delta < 0, 0.0)

    avg_gain = gain.rolling(period).mean()
    avg_loss = loss.rolling(period).mean()

    rs = avg_gain / avg_loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))


def funding_rate_momentum(
    funding_rates: pd.Series, fast: int = 8, slow: int = 24
) -> pd.Series:
    """
    Funding rate momentum indicator.
    Crossover of fast vs slow funding rate EMAs signals regime shifts.
    Positive = longs paying (bearish pressure building)
    Negative = shorts paying (bullish pressure building)
    """
    fast_ema = funding_rates.ewm(span=fast).mean()
    slow_ema = funding_rates.ewm(span=slow).mean()
    return fast_ema - slow_ema


def squeeze_indicator(
    high: pd.Series, low: pd.Series, close: pd.Series,
    bb_length: int = 20, bb_std: float = 2.0,
    kc_length: int = 20, kc_mult: float = 1.5,
) -> pd.DataFrame:
    """
    Squeeze Momentum Indicator (John Carter).
    Detects low volatility compression before explosive moves.

    Returns DataFrame with:
    - squeeze_on: True when BB is inside KC (compression)
    - squeeze_off: True when BB expands outside KC (expansion)
    - momentum: Momentum histogram value
    """
    # Bollinger Bands
    bb = ta.bbands(close, length=bb_length, std=bb_std)

    # Keltner Channels
    kc = ta.kc(high, low, close, length=kc_length, scalar=kc_mult)

    if bb is None or kc is None:
        return pd.DataFrame({"squeeze_on": False, "squeeze_off": False, "momentum": 0},
                           index=close.index)

    bb_upper = bb.iloc[:, 0]  # Upper band
    bb_lower = bb.iloc[:, 2]  # Lower band
    kc_upper = kc.iloc[:, 0]  # Upper channel
    kc_lower = kc.iloc[:, 2]  # Lower channel

    squeeze_on = (bb_lower > kc_lower) & (bb_upper < kc_upper)
    squeeze_off = ~squeeze_on

    # Momentum: linear regression of (close - midline)
    midline = (high.rolling(kc_length).max() + low.rolling(kc_length).min()) / 2
    midline = (midline + close.rolling(kc_length).mean()) / 2
    momentum = close - midline

    return pd.DataFrame({
        "squeeze_on": squeeze_on,
        "squeeze_off": squeeze_off,
        "momentum": momentum,
    })


def market_regime_features(df: pd.DataFrame, lookback: int = 50) -> pd.DataFrame:
    """
    Calculate features for market regime classification.

    Features:
    - volatility (rolling std of returns)
    - trend_strength (efficiency ratio)
    - adx
    - volume_trend
    - mean_reversion_score
    """
    close = df["close"]
    volume = df["volume"]

    returns = close.pct_change()

    # Volatility
    volatility = returns.rolling(lookback).std()

    # Efficiency ratio (directional move / total movement)
    net_move = close.diff(lookback).abs()
    total_move = close.diff().abs().rolling(lookback).sum()
    efficiency_ratio = net_move / total_move.replace(0, np.nan)

    # ADX
    adx_df = ta.adx(df["high"], df["low"], close, length=14)
    adx = adx_df["ADX_14"] if adx_df is not None and "ADX_14" in adx_df.columns else pd.Series(0, index=df.index)

    # Volume trend (is volume increasing?)
    vol_sma_short = volume.rolling(10).mean()
    vol_sma_long = volume.rolling(50).mean()
    volume_trend = vol_sma_short / vol_sma_long.replace(0, np.nan)

    # Mean reversion score (how much price reverts to mean)
    sma = close.rolling(lookback).mean()
    deviation = (close - sma) / sma
    mean_reversion_score = -deviation  # Higher when far below mean

    return pd.DataFrame({
        "volatility": volatility,
        "efficiency_ratio": efficiency_ratio,
        "adx": adx,
        "volume_trend": volume_trend,
        "mean_reversion_score": mean_reversion_score,
    })


def composite_trend_score(df: pd.DataFrame) -> pd.Series:
    """
    Composite trend score combining multiple indicators.
    Returns value between -1 (strong bearish) and 1 (strong bullish).
    """
    close = df["close"]
    scores = []

    # EMA alignment (fast > medium > slow = bullish)
    ema_9 = ta.ema(close, length=9)
    ema_21 = ta.ema(close, length=21)
    ema_50 = ta.ema(close, length=50)

    if ema_9 is not None and ema_21 is not None and ema_50 is not None:
        ema_score = pd.Series(0.0, index=df.index)
        ema_score = ema_score.where(~((ema_9 > ema_21) & (ema_21 > ema_50)), 1.0)
        ema_score = ema_score.where(~((ema_9 < ema_21) & (ema_21 < ema_50)), -1.0)
        scores.append(ema_score * 0.3)

    # RSI position
    rsi = ta.rsi(close, length=14)
    if rsi is not None:
        rsi_score = (rsi - 50) / 50  # -1 to 1
        scores.append(rsi_score * 0.2)

    # MACD histogram direction
    macd = ta.macd(close)
    if macd is not None:
        hist_col = [c for c in macd.columns if "h" in c.lower() or "MACDh" in c]
        if hist_col:
            macd_hist = macd[hist_col[0]]
            macd_score = np.sign(macd_hist) * np.minimum(np.abs(macd_hist) / macd_hist.rolling(50).std().replace(0, np.nan), 1.0)
            scores.append(macd_score * 0.25)

    # Supertrend direction
    st = ta.supertrend(df["high"], df["low"], close, length=10, multiplier=3.0)
    if st is not None:
        dir_col = [c for c in st.columns if "SUPERTd" in c]
        if dir_col:
            st_score = st[dir_col[0]].astype(float)  # 1 or -1
            scores.append(st_score * 0.25)

    if not scores:
        return pd.Series(0.0, index=df.index)

    composite = sum(scores)
    return composite.clip(-1, 1)
