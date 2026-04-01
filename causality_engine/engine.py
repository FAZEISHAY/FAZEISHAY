from __future__ import annotations

from collections.abc import Sequence

from core.contracts import CausalityAssessment, FeatureSet, MarketState, StrategySignal
from core.utils import clamp, confidence_from_components, mean


class CausalityEngine:
    def assess(
        self,
        market_state: MarketState,
        features: FeatureSet,
        chosen_signal: StrategySignal,
        all_signals: Sequence[StrategySignal],
    ) -> CausalityAssessment:
        sign_multiplier = 1.0 if chosen_signal.action == "BUY" else -1.0 if chosen_signal.action == "SELL" else 0.0
        leading_validation = clamp(
            0.50
            + sign_multiplier * features.order_flow_delta * 0.25
            + sign_multiplier * market_state.news_sentiment_score * 0.10
            + features.vwap_bounce_strength * 0.15
        )
        lagging_validation = clamp(
            0.50
            + sign_multiplier * (-features.vwap_deviation) * 8.0 * 0.20
            + (1.0 - min(market_state.spread_bps / 30.0, 1.0)) * 0.15
        )
        opposite_scores = [signal.expected_value for signal in all_signals if signal.action not in {chosen_signal.action, "HOLD"}]
        counterfactual_delta = chosen_signal.expected_value - mean(opposite_scores, 0.0)
        noise_filter_score = clamp(
            (1.0 - max(features.volatility_compression_ratio - 1.0, 0.0)) * 0.35
            + (1.0 - min(abs(features.vwap_deviation) * 25.0, 1.0)) * 0.20
            + market_state.liquidity_score * 0.25
            + (1.0 - min(market_state.spread_bps / 30.0, 1.0)) * 0.20
        )
        correlation_only = chosen_signal.action == "HOLD" or abs(counterfactual_delta) < 0.02 or leading_validation < 0.55
        causal_score = 0.0 if correlation_only else clamp(
            leading_validation * 0.45
            + lagging_validation * 0.15
            + noise_filter_score * 0.25
            + clamp(counterfactual_delta + 0.5) * 0.15
        )
        confidence = confidence_from_components(
            chosen_signal.confidence,
            noise_filter_score,
            leading_validation,
            1.0 - float(correlation_only),
        )
        return CausalityAssessment(
            causal_score=causal_score,
            noise_filter_score=noise_filter_score,
            counterfactual_delta=counterfactual_delta,
            leading_validation=leading_validation,
            lagging_validation=lagging_validation,
            correlation_only=correlation_only,
            confidence=confidence,
        )
