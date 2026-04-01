from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from core.config import EngineConfig
from core.utils import clamp, hash_to_unit


Transport = Callable[[str, float], dict[str, float | str]]


@dataclass
class BaseConnector:
    source_name: str
    transport: Transport | None = None
    config: EngineConfig | None = None

    def __post_init__(self) -> None:
        self.config = self.config or EngineConfig()

    def fetch(self, symbol: str, timestamp: float) -> dict[str, float | str] | None:
        payload = self._normalize(self._raw_payload(symbol, timestamp), symbol, timestamp)
        if float(payload["confidence"]) < self.config.data_confidence_threshold:
            return None
        return payload

    def _raw_payload(self, symbol: str, timestamp: float) -> dict[str, float | str]:
        if self.transport is not None:
            return self.transport(symbol, timestamp)
        return self._fallback_payload(symbol, timestamp)

    def _fallback_payload(self, symbol: str, timestamp: float) -> dict[str, float | str]:
        base = hash_to_unit(f"{self.source_name}:{symbol}:{int(timestamp // 60)}")
        price = 20.0 + base * 180.0
        volume = 100_000.0 + hash_to_unit(f"volume:{symbol}:{self.source_name}") * 4_900_000.0
        confidence = 0.6 + hash_to_unit(f"confidence:{symbol}:{self.source_name}") * 0.39
        return {
            "timestamp": timestamp,
            "symbol": symbol,
            "price": price,
            "volume": volume,
            "confidence": confidence,
        }

    def _normalize(
        self,
        payload: dict[str, float | str],
        symbol: str,
        timestamp: float,
    ) -> dict[str, float | str]:
        return {
            "timestamp": float(payload.get("timestamp", timestamp)),
            "symbol": str(payload.get("symbol", symbol)),
            "price": float(payload.get("price", 0.0)),
            "volume": float(payload.get("volume", 0.0)),
            "confidence": clamp(float(payload.get("confidence", 0.0))),
        }


class YahooFinanceConnector(BaseConnector):
    def __init__(self, transport: Transport | None = None, config: EngineConfig | None = None) -> None:
        super().__init__("yahoo_finance", transport, config)


class AlphaVantageConnector(BaseConnector):
    def __init__(self, transport: Transport | None = None, config: EngineConfig | None = None) -> None:
        super().__init__("alpha_vantage", transport, config)


class NewsSentimentConnector(BaseConnector):
    def __init__(self, transport: Transport | None = None, config: EngineConfig | None = None) -> None:
        super().__init__("news_sentiment", transport, config)

    def _fallback_payload(self, symbol: str, timestamp: float) -> dict[str, float | str]:
        base = hash_to_unit(f"news:{symbol}:{int(timestamp // 300)}")
        confidence = 0.62 + hash_to_unit(f"news-confidence:{symbol}") * 0.35
        sentiment = (base * 2.0) - 1.0
        return {
            "timestamp": timestamp,
            "symbol": symbol,
            "price": sentiment,
            "volume": 1.0,
            "confidence": confidence,
            "sentiment": sentiment,
        }

    def _normalize(
        self,
        payload: dict[str, float | str],
        symbol: str,
        timestamp: float,
    ) -> dict[str, float | str]:
        normalized = super()._normalize(payload, symbol, timestamp)
        normalized["sentiment"] = clamp(float(payload.get("sentiment", normalized["price"])), -1.0, 1.0)
        return normalized
