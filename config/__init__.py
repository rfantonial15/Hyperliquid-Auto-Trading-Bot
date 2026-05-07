"""Configuration loader for the trading bot."""

import os
import yaml
from pathlib import Path
from dotenv import load_dotenv
from typing import Any

load_dotenv()

CONFIG_PATH = Path(__file__).parent / "config.yaml"

def load_config(path: Path = CONFIG_PATH) -> dict[str, Any]:
    """Load and validate YAML config with env variable substitution."""
    with open(path, "r") as f:
        raw = f.read()

    # Substitute environment variables
    for key, value in os.environ.items():
        raw = raw.replace(f"${{{key}}}", value)

    config = yaml.safe_load(raw)
    _validate_config(config)
    return config


def _validate_config(config: dict) -> None:
    """Basic config validation."""
    required_sections = ["general", "exchange", "symbols", "risk", "strategies"]
    for section in required_sections:
        if section not in config:
            raise ValueError(f"Missing required config section: {section}")

    if config["risk"]["max_risk_per_trade_pct"] > 2.0:
        raise ValueError("max_risk_per_trade_pct cannot exceed 2% — this is a safety limit")

    if config["risk"]["leverage"]["max"] > 50:
        raise ValueError("Hyperliquid max leverage is 50x")


def get_config(force_reload: bool = False) -> dict[str, Any]:
    """Singleton config accessor."""
    if force_reload or not hasattr(get_config, "_cache"):
        get_config._cache = load_config()
    return get_config._cache
