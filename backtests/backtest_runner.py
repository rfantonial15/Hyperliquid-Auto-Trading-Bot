"""
Backtest Runner — One-command execution script.

Usage:
    python -m backtests.backtest_runner
    python -m backtests.backtest_runner --symbols BTC/USDC:USDC ETH/USDC:USDC
    python -m backtests.backtest_runner --start 2024-06-01 --end 2025-01-01
"""

import asyncio
import argparse
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from config import get_config
from utils.logger import setup_logging
from backtests.backtest_engine import BacktestEngine


def parse_args():
    parser = argparse.ArgumentParser(description="HyperQuant Backtest Runner")
    parser.add_argument("--symbols", nargs="+", help="Symbols to backtest")
    parser.add_argument("--start", type=str, help="Start date (YYYY-MM-DD)")
    parser.add_argument("--end", type=str, help="End date (YYYY-MM-DD)")
    parser.add_argument("--capital", type=float, help="Initial capital")
    parser.add_argument("--strategy", type=str,
                        choices=["master", "trend_following", "mean_reversion", "momentum_breakout"],
                        help="Strategy to backtest")
    return parser.parse_args()


async def main():
    args = parse_args()
    config = get_config()

    # Apply CLI overrides
    if args.symbols:
        config["symbols"]["active"] = args.symbols
    if args.start:
        config["backtesting"]["start_date"] = args.start
    if args.end:
        config["backtesting"]["end_date"] = args.end
    if args.capital:
        config["backtesting"]["initial_capital"] = args.capital
    if args.strategy:
        config["strategies"]["active_strategy"] = args.strategy

    setup_logging("INFO")

    print("\n🔬 HyperQuant Backtest Runner")
    print(f"   Symbols: {config['symbols']['active']}")
    print(f"   Period:  {config['backtesting']['start_date']} → {config['backtesting']['end_date']}")
    print(f"   Capital: ${config['backtesting']['initial_capital']:,.2f}")
    print(f"   Strategy: {config['strategies']['active_strategy']}")
    print()

    engine = BacktestEngine(config)
    results = await engine.run()
    engine.print_report(results)


if __name__ == "__main__":
    asyncio.run(main())
