from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict
from datetime import datetime, timezone
from typing import Any

from core.config import EngineConfig
from core.contracts import MarketState, MetaState
from core.orchestrator import Orchestrator
from core.utils import clamp, confidence_from_components, mean, normalized_change
from data_layer.connectors import AlphaVantageConnector, NewsSentimentConnector, YahooFinanceConnector
from data_layer.universe import UniverseManager
from meta_optimizer.engine import MetaOptimizer
from portfolio_engine.engine import PortfolioEngine


class TradingRuntimeLoop:
    def __init__(self, config: EngineConfig | None = None) -> None:
        self.config = config or EngineConfig()
        self.yahoo_connector = YahooFinanceConnector(config=self.config)
        self.alpha_vantage_connector = AlphaVantageConnector(config=self.config)
        self.news_connector = NewsSentimentConnector(config=self.config)
        self.universe_manager = UniverseManager(config=self.config)
        self.portfolio_engine = PortfolioEngine()
        self.portfolio_state = self.portfolio_engine.bootstrap()
        self.meta_optimizer = MetaOptimizer(self.config)
        self.meta_state: MetaState | None = None
        self.orchestrator = Orchestrator(self.config)
        self.price_history: dict[str, list[float]] = defaultdict(list)
        self.volume_history: dict[str, list[float]] = defaultdict(list)
        self.execution_log: list[dict[str, Any]] = []

    def run_tick(self, symbol: str, timestamp: float | None = None) -> dict[str, Any]:
        now = timestamp if timestamp is not None else datetime.now(tz=timezone.utc).timestamp()
        raw_points = self.fetch_data(symbol, now)
        self.universe_manager.refresh(now, {symbol: raw_points["yahoo"] or raw_points["alpha"] or {}})
        cleaned_points = self.preprocess_data(raw_points)
        market_state = self.build_market_state(symbol, now, cleaned_points)
        self.price_history[symbol].append(market_state.price)
        self.volume_history[symbol].append(market_state.volume)
        self.price_history[symbol] = self.price_history[symbol][-50:]
        self.volume_history[symbol] = self.volume_history[symbol][-50:]
        decision, bundle = self.orchestrator.process_market_state(
            market_state,
            self.price_history[symbol],
            self.volume_history[symbol],
            self.portfolio_state,
            self.meta_state,
        )
        self.portfolio_state, log_entry = self.portfolio_engine.post_trade_update(
            self.portfolio_state,
            decision,
            bundle["chosen_signal"],
            bundle["execution"],
            bundle["risk"],
            market_state.price,
        )
        self.meta_state = self.meta_optimizer.optimize(self.portfolio_state, bundle["meta_state"], now)
        log_entry["decision"] = asdict(decision)
        self.execution_log.append(log_entry)
        return {
            "decision": asdict(decision),
            "market_state": asdict(market_state),
            "bundle": self._serialize_bundle(bundle),
            "portfolio": asdict(self.portfolio_state),
            "meta_state": asdict(self.meta_state),
            "log_entry": log_entry,
        }

    def fetch_data(self, symbol: str, timestamp: float) -> dict[str, dict[str, float | str] | None]:
        return {
            "yahoo": self.yahoo_connector.fetch(symbol, timestamp),
            "alpha": self.alpha_vantage_connector.fetch(symbol, timestamp),
            "news": self.news_connector.fetch(symbol, timestamp),
        }

    def preprocess_data(
        self,
        raw_points: dict[str, dict[str, float | str] | None],
    ) -> dict[str, dict[str, float | str]]:
        cleaned: dict[str, dict[str, float | str]] = {}
        for name, point in raw_points.items():
            if point is None:
                continue
            price = float(point["price"])
            volume = float(point["volume"])
            confidence = float(point["confidence"])
            if name != "news" and (price <= 0.0 or volume <= 0.0):
                continue
            if confidence < self.config.data_confidence_threshold:
                continue
            normalized = dict(point)
            normalized["timestamp"] = float(int(float(point["timestamp"])))
            cleaned[name] = normalized
        return cleaned

    def build_market_state(
        self,
        symbol: str,
        timestamp: float,
        cleaned_points: dict[str, dict[str, float | str]],
    ) -> MarketState:
        yahoo = cleaned_points.get("yahoo")
        alpha = cleaned_points.get("alpha")
        news = cleaned_points.get("news")
        yahoo_price = float(yahoo["price"]) if yahoo else 0.0
        alpha_price = float(alpha["price"]) if alpha else yahoo_price
        yahoo_volume = float(yahoo["volume"]) if yahoo else 0.0
        alpha_volume = float(alpha["volume"]) if alpha else yahoo_volume
        confidences = [float(point["confidence"]) for point in cleaned_points.values()] or [0.0]
        price = mean([value for value in [yahoo_price, alpha_price] if value > 0.0], 0.0)
        volume = mean([value for value in [yahoo_volume, alpha_volume] if value > 0.0], 0.0)
        price_cross_check = abs(normalized_change(yahoo_price or price, alpha_price or price)) if price else 0.0
        volatility = clamp(price_cross_check * 4.0 + (1.0 - mean(confidences)) * 0.2, 0.0, 1.0)
        news_sentiment_score = float(news.get("sentiment", news.get("price", 0.0))) if news else 0.0
        liquidity_score = clamp(
            min(volume / 5_000_000.0, 1.0) * 0.70
            + (1.0 - min(price_cross_check * 25.0, 1.0)) * 0.30
        )
        order_book_depth = volume * (0.50 + mean(confidences) * 0.50)
        spread_bps = max(price_cross_check * 10_000.0, 1.0)
        vwap_numerator = sum(
            [
                yahoo_price * yahoo_volume if yahoo else 0.0,
                alpha_price * alpha_volume if alpha else 0.0,
            ]
        )
        total_volume = max(yahoo_volume + alpha_volume, 1.0)
        vwap = vwap_numerator / total_volume if total_volume else price
        history = self.price_history[symbol] or [price]
        high = max([price, *history[-10:]])
        low = min([price, *history[-10:]])
        open_price = history[0]
        close_price = history[-1]
        dt = datetime.fromtimestamp(timestamp, tz=timezone.utc)
        if dt.hour < 13 or (dt.hour == 13 and dt.minute < 30):
            session_phase = "PREMARKET"
        elif dt.hour == 13 and dt.minute < 45:
            session_phase = "OPENING_AUCTION"
        elif dt.hour >= 19 and dt.minute >= 45:
            session_phase = "CLOSING_AUCTION"
        else:
            session_phase = "REGULAR"
        hidden_liquidity_score = clamp(liquidity_score * 0.70 + (1.0 - min(spread_bps / 20.0, 1.0)) * 0.30)
        confidence = confidence_from_components(*confidences)
        return MarketState(
            symbol=symbol,
            timestamp=timestamp,
            price=price,
            volume=volume,
            volatility=volatility,
            order_book_depth=order_book_depth,
            news_sentiment_score=news_sentiment_score,
            liquidity_score=liquidity_score,
            spread_bps=spread_bps,
            vwap=vwap or price,
            high=high,
            low=low,
            open_price=open_price,
            close_price=close_price,
            session_phase=session_phase,
            halted=False,
            sec_filing_intensity=clamp(abs(news_sentiment_score) * 0.40),
            earnings_shock=clamp(abs(news_sentiment_score) * 0.60 if volatility > 0.12 else 0.10),
            confidence=confidence,
            metadata={
                "bid_depth": order_book_depth * 0.52,
                "ask_depth": order_book_depth * 0.48,
                "aggressive_buy_volume": volume * (0.50 + news_sentiment_score * 0.10),
                "aggressive_sell_volume": volume * (0.50 - news_sentiment_score * 0.10),
                "hidden_liquidity_score": hidden_liquidity_score,
                "latency_ms": 25.0,
                "regime_hint": "UNKNOWN",
            },
        )

    def _serialize_bundle(self, bundle: dict[str, object]) -> dict[str, object]:
        serialized: dict[str, object] = {}
        for key, value in bundle.items():
            if isinstance(value, list):
                serialized[key] = [asdict(item) for item in value]
            else:
                serialized[key] = asdict(value)
        return serialized


def main(symbol: str = "EQ0001") -> dict[str, Any]:
    loop = TradingRuntimeLoop()
    return loop.run_tick(symbol)


if __name__ == "__main__":
    import json

    print(json.dumps(main(), indent=2, sort_keys=True))
