from __future__ import annotations

from core.contracts import FeatureSet, GameTheoryAssessment, MarketState, RegimeAssessment
from core.utils import clamp, confidence_from_components


class GameTheoryEngine:
    def assess(
        self,
        market_state: MarketState,
        regime: RegimeAssessment,
        features: FeatureSet,
    ) -> GameTheoryAssessment:
        stop_hunt_probability = clamp(
            abs(features.liquidity_imbalance) * 0.30
            + features.multi_touch_detection * 0.25
            + (1.0 - market_state.liquidity_score) * 0.25
            + min(abs(features.vwap_deviation) * 20.0, 1.0) * 0.20
        )
        liquidity_sweep_zones = clamp(
            features.multi_touch_detection * 0.30
            + min(abs(features.vwap_deviation) * 18.0, 1.0) * 0.30
            + abs(features.order_flow_delta) * 0.20
            + (0.20 if regime.regime in {"LOW_LIQUIDITY", "CHOP"} else 0.05)
        )
        institutional_positioning = clamp(
            0.50
            + features.order_flow_delta * 0.25
            + features.liquidity_imbalance * 0.15
            + market_state.news_sentiment_score * 0.10
        )
        retail_trap_detection = clamp(
            stop_hunt_probability * 0.40
            + liquidity_sweep_zones * 0.30
            + (0.20 if regime.regime == "CHOP" else 0.05)
            + min(abs(features.angle_of_approach_to_vwap), 1.0) * 0.10
        )
        adaptive_market_response = clamp(
            market_state.liquidity_score * 0.35
            + (1.0 - min(market_state.spread_bps / 25.0, 1.0)) * 0.20
            + (0.30 if regime.regime == "TREND" else 0.15 if regime.regime == "CHOP" else 0.05)
            + (1.0 - stop_hunt_probability) * 0.15
        )
        game_score = clamp(
            institutional_positioning * 0.25
            + (1.0 - retail_trap_detection) * 0.25
            + (1.0 - stop_hunt_probability) * 0.20
            + adaptive_market_response * 0.30
        )
        confidence = confidence_from_components(
            market_state.confidence,
            features.confidence,
            adaptive_market_response,
            1.0 - retail_trap_detection,
        )
        return GameTheoryAssessment(
            stop_hunt_probability=stop_hunt_probability,
            liquidity_sweep_zones=liquidity_sweep_zones,
            institutional_positioning=institutional_positioning,
            retail_trap_detection=retail_trap_detection,
            adaptive_market_response=adaptive_market_response,
            game_score=game_score,
            confidence=confidence,
        )
