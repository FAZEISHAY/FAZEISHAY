from __future__ import annotations

from collections.abc import Sequence

from core.contracts import FeatureSet, MarketState
from core.utils import clamp, confidence_from_components, normalized_change, safe_div, sign, slope, stdev


class FeatureEngine:
    def compute(
        self,
        market_state: MarketState,
        price_window: Sequence[float],
        volume_window: Sequence[float],
    ) -> FeatureSet:
        effective_prices = list(price_window) or [market_state.price]
        recent_prices = effective_prices[-5:]
        full_std = stdev(effective_prices) or max(market_state.price * 0.002, 0.01)
        recent_std = stdev(recent_prices)
        vwap_deviation = normalized_change(market_state.price, market_state.vwap)
        touches = sum(1 for price in effective_prices if abs(normalized_change(price, market_state.vwap)) <= 0.003)
        multi_touch_detection = clamp(safe_div(touches, max(len(effective_prices), 1)) * 4.0)
        angle_of_approach = clamp(slope([normalized_change(price, market_state.vwap) for price in effective_prices]) * 12.0, -1.0, 1.0)
        bid_depth = float(market_state.metadata.get("bid_depth", market_state.order_book_depth / 2.0))
        ask_depth = float(market_state.metadata.get("ask_depth", market_state.order_book_depth / 2.0))
        buy_volume = float(market_state.metadata.get("aggressive_buy_volume", market_state.volume / 2.0))
        sell_volume = float(market_state.metadata.get("aggressive_sell_volume", market_state.volume / 2.0))
        liquidity_imbalance = clamp(safe_div(bid_depth - ask_depth, bid_depth + ask_depth, 0.0), -1.0, 1.0)
        order_flow_delta = clamp(safe_div(buy_volume - sell_volume, buy_volume + sell_volume, 0.0), -1.0, 1.0)
        volatility_compression_ratio = clamp(safe_div(recent_std, full_std, 1.0), 0.0, 2.0)
        recent_direction = sign(recent_prices[-1] - recent_prices[0]) if len(recent_prices) >= 2 else 0
        vwap_side = sign(market_state.price - market_state.vwap)
        bounce_alignment = 1.0 if recent_direction != 0 and recent_direction == vwap_side else 0.4
        vwap_touch_quality_score = clamp(
            (1.0 - min(abs(vwap_deviation) * 30.0, 1.0)) * 0.45
            + market_state.liquidity_score * 0.25
            + (1.0 - min(market_state.spread_bps / 25.0, 1.0)) * 0.15
            + multi_touch_detection * 0.15
        )
        vwap_bounce_strength = clamp(
            vwap_touch_quality_score * 0.45
            + (1.0 - min(abs(angle_of_approach), 1.0)) * 0.20
            + (0.5 + 0.5 * abs(order_flow_delta)) * 0.20
            + bounce_alignment * 0.15
        )
        confidence = confidence_from_components(
            market_state.confidence,
            market_state.liquidity_score,
            1.0 - min(abs(vwap_deviation) * 15.0, 1.0),
            min(len(effective_prices) / 20.0, 1.0),
            min(len(volume_window) / 20.0, 1.0),
        )
        return FeatureSet(
            symbol=market_state.symbol,
            timestamp=market_state.timestamp,
            vwap_deviation=vwap_deviation,
            vwap_touch_quality_score=vwap_touch_quality_score,
            multi_touch_detection=multi_touch_detection,
            angle_of_approach_to_vwap=angle_of_approach,
            liquidity_imbalance=liquidity_imbalance,
            order_flow_delta=order_flow_delta,
            volatility_compression_ratio=volatility_compression_ratio,
            vwap_bounce_strength=vwap_bounce_strength,
            confidence=confidence,
        )
