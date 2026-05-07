# HyperQuant — Institutional-Grade Hyperliquid Perpetual Futures Trading Bot

> **DISCLAIMER**: Trading on Hyperliquid involves high risk of total capital loss due to leverage. Perpetual futures are complex instruments. This software is provided "as-is" for educational and research purposes. This is NOT financial advice. Use at your own risk. Past performance (including backtests) does not guarantee future results. Always start with testnet and small capital.

---

## Overview

HyperQuant is a production-ready, modular algorithmic trading bot designed exclusively for **Hyperliquid** — the on-chain perpetual futures DEX. It combines multi-strategy signal generation, institutional-grade risk management, and Hyperliquid-specific mechanics awareness.

### Key Features

- **3 Advanced Strategies** + Master dynamic selector
  - Multi-timeframe Trend Following (HMA/EMA + ADX + volume)
  - Mean Reversion Scalping (Bollinger + RSI + orderbook imbalance)
  - Momentum Breakout (Supertrend + Ichimoku + regime detection)
- **Institutional Risk Management** (the core of profitability)
  - ATR-based position sizing (0.5-1% risk per trade)
  - Daily/weekly drawdown limits with circuit breakers
  - Funding rate filtering and exploitation
  - Correlation & exposure limits
  - Dynamic leverage management respecting Hyperliquid tiers
- **Hyperliquid-Native**
  - CCXT Pro (primary) + hyperliquid-python-sdk (fallback)
  - Oracle price awareness, OI cap monitoring
  - Funding rate analysis (hourly payments)
  - Testnet/mainnet toggle
- **Ultra-Realistic Backtesting**
  - Simulates slippage, fees, funding payments, latency
  - Walk-forward analysis + Monte Carlo simulation
  - Full reporting: Sharpe, Sortino, Calmar, Profit Factor, etc.
- **Live Trading Features**
  - Real-time WebSocket data feeds
  - Telegram alerts for all events
  - Graceful shutdown and auto-reconnect
  - Streamlit dashboard for monitoring
- **Production-Ready**
  - Docker + docker-compose deployment
  - Structured logging with rotation
  - Async-first architecture
  - Comprehensive error handling

---

## Project Structure

```
TRADING BOT/
├── config/
│   ├── __init__.py          # Config loader with env substitution
│   └── config.yaml          # Master configuration (all parameters)
├── strategies/
│   ├── __init__.py
│   ├── base_strategy.py     # Abstract base strategy interface
│   ├── trend_following.py   # Strategy 1: Multi-TF trend following
│   ├── mean_reversion.py    # Strategy 2: BB + RSI scalping
│   ├── momentum_breakout.py # Strategy 3: Supertrend + Ichimoku
│   └── strategy_master.py   # Dynamic strategy combiner
├── indicators/
│   ├── __init__.py
│   └── custom_indicators.py # HMA, VWRSI, squeeze, regime features
├── risk/
│   ├── __init__.py
│   └── risk_manager.py      # Position sizing, drawdowns, circuit breakers
├── utils/
│   ├── __init__.py
│   ├── exchange_client.py   # CCXT + SDK unified client
│   ├── data_feed.py         # WebSocket + REST data management
│   ├── telegram_notifier.py # Trade alerts via Telegram
│   ├── logger.py            # Structured logging setup
│   └── helpers.py           # ATR, position sizing, HL-specific helpers
├── backtests/
│   ├── __init__.py
│   ├── backtest_engine.py   # Realistic backtesting engine
│   └── backtest_runner.py   # One-command backtest execution
├── ml_models/
│   ├── __init__.py
│   └── regime_detector.py   # LightGBM regime classifier + training
├── dashboard/
│   ├── __init__.py
│   └── app.py               # Streamlit live monitoring dashboard
├── logs/                    # Auto-created log directory
├── data/                    # Historical data for backtesting
├── main.py                  # Main entry point
├── requirements.txt         # Python dependencies
├── .env.example             # Environment variable template
├── Dockerfile               # Production Docker image
├── docker-compose.yml       # Docker Compose for bot + dashboard
└── README.md                # This file
```

---

## Setup Instructions

### Prerequisites

- **Python 3.11 or 3.12** (3.12 recommended)
- TA-Lib C library ([installation guide](https://github.com/TA-Lib/ta-lib-python#dependencies))
- Git
- Docker is **NOT required** — the bot runs 100% locally on your machine

### Step 1: Install Locally (No Docker)

```bash
# Navigate to the project folder
cd "C:\TRADING BOT"

# Create virtual environment with Python 3.12
python -m venv venv

# Activate (Windows PowerShell)
venv\Scripts\activate
# Activate (Windows CMD)
venv\Scripts\activate.bat
# Activate (Linux/Mac)
source venv/bin/activate

# Install TA-Lib system dependency first
# Windows: Download .whl from https://github.com/cgohlke/talib-build/releases
#   Example: pip install TA_Lib-0.4.28-cp312-cp312-win_amd64.whl
# Linux: sudo apt-get install libta-lib-dev
# Mac: brew install ta-lib

# Install Python dependencies
pip install -r requirements.txt
```

### Step 2: Create Hyperliquid API Wallet

1. Go to [app.hyperliquid.xyz](https://app.hyperliquid.xyz)
2. Connect your wallet
3. Navigate to **Settings** → **API Wallet**
4. Click **Create API Wallet**
5. **IMPORTANT**: Save the private key securely — it's shown only once
6. The API wallet address and private key are what you need

**SECURITY NOTE**: API wallets on Hyperliquid have **ZERO withdrawal rights** by default. This means even if your private key is compromised, the attacker can only trade — they CANNOT withdraw your funds. This is a critical safety feature. Never enable withdrawal rights on your API wallet.

### Step 3: Configure Environment

```bash
# Copy the example env file
cp .env.example .env

# Edit .env with your credentials
# NEVER commit .env to version control!
```

Edit `.env`:
```
HYPERLIQUID_WALLET_ADDRESS=0xYourAPIWalletAddress
HYPERLIQUID_PRIVATE_KEY=0xYourAPIWalletPrivateKey
HYPERLIQUID_NETWORK=testnet

# Optional: Telegram alerts
TELEGRAM_TOKEN=your_bot_token
TELEGRAM_CHAT_ID=your_chat_id
```

### Step 4: Configure Strategy & Risk Parameters

Edit `config/config.yaml` to customize:
- Active symbols
- Strategy parameters and weights
- Risk limits (drawdown, position sizing, leverage)
- Timeframes
- Backtesting parameters

**Critical risk settings (already tuned for $100–$300 accounts):**
```yaml
risk:
  max_risk_per_trade_pct: 0.25  # Only 0.25% risk per trade ($0.50 on $200)
  drawdown:
    daily_limit_pct: 5.0        # Pause ALL trading at -5% daily
    weekly_limit_pct: 10.0      # Pause at -10% weekly
    risk_reduction_threshold_pct: 3.0  # Start reducing risk at -3%
  leverage:
    default: 3                  # 3x — conservative and safe
    max: 10                     # HARD CAP — never higher for small accounts
  liquidation:
    min_buffer_multiplier: 1.5  # Liq price must be 1.5x beyond stop-loss
```

---

## Usage

### Backtesting (Always Do This First!)

```bash
# Run full backtest with default config
python -m backtests.backtest_runner

# Backtest specific symbols
python -m backtests.backtest_runner --symbols "BTC/USDC:USDC" "ETH/USDC:USDC"

# Custom date range
python -m backtests.backtest_runner --start 2024-06-01 --end 2025-01-01

# Specific strategy
python -m backtests.backtest_runner --strategy trend_following
```

**Backtest report includes:**
- Total P&L, Win Rate, Profit Factor, Expectancy
- Sharpe, Sortino, Calmar ratios
- Max Drawdown
- Funding P&L breakdown
- Walk-forward analysis results
- Monte Carlo simulation (ruin probability, confidence intervals)

### Paper Trading (Testnet)

```bash
# Start in paper mode on testnet (recommended first step)
python main.py --mode paper --network testnet
```

### Live Trading

```bash
# ⚠️ Only after thorough backtesting and paper trading!
# Start with SMALL capital on testnet first

# Testnet live trading
python main.py --mode live --network testnet

# Mainnet live trading (REAL MONEY — be careful!)
python main.py --mode live --network mainnet
```

### Dashboard

```bash
# Launch Streamlit dashboard
streamlit run dashboard/app.py
```

### Running 24/7 Locally (No Docker Needed)

The bot runs 100% locally. No Docker, no cloud, no servers required.

**Windows (keep terminal open):**
```bash
# Just run it — keep the terminal open
python main.py

# Or use pythonw to run without a visible window
pythonw main.py
```

**Windows (background with nssm, optional):**
```bash
# Install NSSM (Non-Sucking Service Manager) if you want auto-restart
# Then register as a Windows service
nssm install HyperQuant "C:\TRADING BOT\venv\Scripts\python.exe" "C:\TRADING BOT\main.py"
nssm start HyperQuant
```

**Linux/Mac (tmux — recommended for 24/7):**
```bash
# Start in tmux session
tmux new -s hyperbot
cd "TRADING BOT" && python main.py

# Detach: Ctrl+B then D (bot keeps running)
# Re-attach later: tmux attach -t hyperbot
# Stop: tmux kill-session -t hyperbot
```

### Docker Deployment (Optional)

Docker is completely optional. Only use if you prefer containers.

```bash
docker-compose up -d trading-bot           # Bot only
docker-compose --profile dashboard up -d   # Bot + dashboard
docker-compose logs -f trading-bot         # View logs
docker-compose down                        # Stop
```

---

## Strategy Details

### Strategy 1: Multi-Timeframe Trend Following

| Component | Details |
|-----------|---------|
| Entry | EMA pullback on 5m when 4h trend is confirmed |
| Trend Filter | ADX > 25 on higher timeframe |
| Volume | Must exceed 1.5x 20-period SMA |
| Funding | Skips if funding rate opposes position |
| Stop Loss | 2x ATR trailing |
| Take Profit | Scaled: 50% at 2 ATR, 30% at 3.5 ATR, 20% at 5 ATR |

### Strategy 2: Mean Reversion Scalping

| Component | Details |
|-----------|---------|
| Entry | Price at outer Bollinger Band + RSI extreme |
| Confirmation | Orderbook imbalance supports reversal |
| Timeframe | 1m/5m for fast execution |
| Stop Loss | 1.5x ATR (tight for scalps) |
| Take Profit | BB midline (70%) + opposite BB (30% for extreme signals) |
| Max Hold | 120 minutes |

### Strategy 3: Momentum Breakout

| Component | Details |
|-----------|---------|
| Regime | LightGBM/rule-based classification |
| Entry | Supertrend flip + Ichimoku cloud confirmation |
| Multi-TF | Higher timeframe Supertrend alignment |
| Stop Loss | 2-2.5x ATR (wider for breakouts) |
| Take Profit | Scaled with regime-adjusted targets |

### Master Strategy

Dynamically combines all three based on:
- Market regime (trending → trend following, volatile → momentum, ranging → skip)
- Funding rate environment
- Strategy agreement (confidence boost when multiple agree)
- Conflict resolution (opposing signals → no trade)

---

## Risk Management Deep Dive

Risk management is the **most important** component (70% of profitability). The bot implements:

1. **Position Sizing**: Risk exactly 0.25% of equity per trade (fee-aware), calculated using ATR-based stop distance
2. **Drawdown Limits**: Auto-pause at -5% daily, -10% weekly, -20% monthly
3. **Progressive Risk Reduction**: Halves risk at 3% drawdown (not 5%) — start protecting early
4. **Consecutive Loss Reduction**: Halves risk again after 3 consecutive losses (stacks with drawdown reduction)
5. **Circuit Breakers**: Activate on 4 consecutive losses, extreme volatility, high spreads, oracle divergence, or OI cap proximity
6. **Liquidation Buffer**: Liquidation price must be at least 1.5x further than your stop-loss. If not, leverage is automatically reduced until safe
7. **Correlation Checks**: Real rolling Pearson correlation between active positions — blocks new positions in highly correlated assets (>0.7)
8. **Funding Awareness**: Avoids entering positions that would pay high funding. Optionally exploits extreme funding (trade against the crowd)
9. **Fee Simulation**: Real Hyperliquid fees (taker 0.045%, maker 0.015%) are deducted from risk budget during position sizing
10. **Real Trailing Stops**: ATR-based trailing with breakeven trigger (moves stop to entry + fees after 1 ATR profit)
11. **Leverage Tiers**: Respects real Hyperliquid per-asset leverage tiers (BTC 40x small / ETH 25x / SOL 20x / alts lower)
12. **Emergency Kill Switch**: Circuit breaker pauses ALL trading with 6-hour cooldown

---

## Hyperliquid-Specific Notes

- **Funding**: Paid/received hourly (not 8h like CEXs). Factor this into hold time decisions.
- **Oracle Price**: Hyperliquid uses oracle prices for liquidations. Resting orders >1% from oracle may be rejected on low-liquidity assets.
- **Open Interest Caps**: Each asset has OI limits. The bot monitors proximity to caps.
- **Leverage Tiers**: Max leverage decreases with position size. The bot dynamically adjusts.
- **Fees**: Taker 0.045%, Maker 0.015% (base tier, 2025). Fee tiers improve with volume.
- **Settlement**: USDC-settled perpetuals on L1.

---

## Training the Regime Detection Model

```python
# Optional: Train LightGBM regime classifier on your data
from ml_models.regime_detector import RegimeDetector
import pandas as pd

# Load your historical data (must have OHLCV columns)
data = pd.read_csv("data/BTC_USDC_USDC.csv", parse_dates=["timestamp"], index_col="timestamp")

# Train and save model
RegimeDetector.train_model(data)
```

---

## Safe Deployment Checklist

1. [ ] **Backtest** all strategies on 1+ year of data
2. [ ] Review backtest metrics: Sharpe > 1.5, Max DD < 15%, Profit Factor > 1.5
3. [ ] **Paper trade** on testnet for at least 2 weeks
4. [ ] Compare paper results with backtest expectations
5. [ ] Start live with **10% of intended capital**
6. [ ] Monitor for 1+ week, comparing with expected performance
7. [ ] Gradually increase capital over weeks if results are consistent
8. [ ] **Never** deploy untested parameter changes directly to live
9. [ ] Set up Telegram alerts and monitor them
10. [ ] Keep the kill switch (circuit breaker) settings conservative

---

## Troubleshooting

| Issue | Solution |
|-------|----------|
| `TA-Lib not found` | Install TA-Lib C library first (see prerequisites) |
| `CCXT authentication error` | Verify wallet address and private key in .env |
| `Rate limit exceeded` | Increase `rate_limit_ms` in config.yaml |
| `Insufficient margin` | Reduce leverage or position size in risk config |
| `WebSocket disconnected` | Bot auto-reconnects; check network stability |
| `OI cap reached` | Bot will skip that symbol automatically |

---

## Contributing

1. Fork the repository
2. Create a feature branch
3. Add tests for new functionality
4. Submit a pull request

---

## License

MIT License — See LICENSE file for details.

---

**⚠️ FINAL WARNING**: This bot trades with real money on Hyperliquid when in live mode. Cryptocurrency perpetual futures are extremely risky. You can lose your entire capital. Only trade with money you can afford to lose completely. The authors are not responsible for any financial losses.
#   H y p e r l i q u i d - A u t o - T r a d i n g - B o t  
 