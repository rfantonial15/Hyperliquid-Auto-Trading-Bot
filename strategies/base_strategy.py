"""Base strategy interface that all strategies must implement."""

from abc import ABC, abstractmethod
from typing import Any
import pandas as pd
import structlog

log = structlog.get_logger()


class BaseStrategy(ABC):
    """
    Abstract base for all trading strategies.

    Each strategy must implement:
    - analyze(): Process market data and generate raw signals
    - get_signal(): Return a formatted signal dict or None
    """

    def __init__(self, name: str, config: dict, exchange, risk_manager):
        self.name = name
        self.config = config
        self.exchange = exchange
        self.risk_manager = risk_manager
        self.params = config["strategies"].get(name, {})
        self.enabled = self.params.get("enabled", True)

    @abstractmethod
    async def analyze(self, symbol: str, market_data: dict[str, pd.DataFrame]) -> dict | None:
        """
        Analyze market data for a single symbol across timeframes.

        Args:
            symbol: Trading pair
            market_data: {timeframe: DataFrame} with OHLCV data

        Returns:
            Signal dict or None if no signal
        """
        pass

    def _create_signal(
        self,
        symbol: str,
        side: str,
        entry_price: float,
        stop_loss: float,
        confidence: float,
        take_profit_levels: list[dict] | None = None,
        leverage: int | None = None,
        metadata: dict | None = None,
    ) -> dict:
        """Create a standardized signal dict."""
        return {
            "symbol": symbol,
            "side": side,
            "strategy": self.name,
            "entry_price": entry_price,
            "stop_loss": stop_loss,
            "confidence": min(max(confidence, 0.0), 1.0),
            "take_profit_levels": take_profit_levels or [],
            "leverage": leverage or self.config["risk"]["leverage"]["default"],
            "metadata": metadata or {},
        }
