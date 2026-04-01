from __future__ import annotations

from collections.abc import Sequence

from core.contracts import FeatureSet, MarketState, RegimeAssessment, StrategySignal
from core.utils import clamp, confidence_from_components, mean


class StrategyEngine:
    def evaluate(
        self,
        market_state: MarketState,
        regime: RegimeAssessment,
        features: FeatureSet,
        historical_outcomes: dict[str, tuple[float, ...]],
    ) -> list[StrategySignal]:
        return [
            self._vwap_bounce_rejection(market_state, regime, features, historical_outcomes),
            self._liquidity_trap_reversal(market_state, regime, features, historical_outcomes),
            self._momentum_breakout(market_state, regime, features, historical_outcomes),
            self._mean_reversion_fade(market_state, regime, features, historical_outcomes),
        ]

    def _history_score(self, strategy: str, historical_outcomes: dict[str, tuple[float, ...]]) -> float:
        history = historical_outcomes.get(strategy, ())
        if not history:
            return 0.55
        return clamp(0.5 + mean(history[-20:], 0.0) * 10.0)

    def _build_signal(
        self,
        name: str,
        action: str,
        market_state: MarketState,
        edge: float,
        regime_fit: float,
        liquidity_fit: float,
        confidence: float,
        history_score: float,
    ) -> StrategySignal:
        p_value = clamp(0.50 - edge * 0.42 + (1.0 - history_score) * 0.15, 0.001, 0.50)
        interval_width = clamp(0.40 - edge * 0.22 + p_value * 0.12, 0.05, 0.50)
        confidence_interval = (
            clamp(edge - interval_width / 2.0),
            clamp(edge + interval_width / 2.0),
        )
        out_of_sample_score = clamp(history_score * 0.65 + (1.0 - p_value) * 0.35)
        expected_value = edge * regime_fit * liquidity_fit * out_of_sample_score
        return StrategySignal(
            name=name,
            symbol=market_state.symbol,
            timestamp=market_state.timestamp,
            action=action,
            edge=edge,
            expected_value=expected_value,
            regime_fit=regime_fit,
            liquidity_fit=liquidity_fit,
            confidence=confidence,
            confidence_interval=confidence_interval,
            p_value=p_value,
            out_of_sample_score=out_of_sample_score,
        )

    def _vwap_bounce_rejection(
        self,
        market_state: MarketState,
        regime: RegimeAssessment,
        features: FeatureSet,
        historical_outcomes: dict[str, tuple[float, ...]],
    ) -> StrategySignal:
        strategy = "VWAP Bounce / Rejection"
        deviation = features.vwap_deviation
        edge = clamp(
            features.vwap_touch_quality_score * 0.35
            + features.vwap_bounce_strength * 0.35
            + (1.0 - min(abs(deviation) * 25.0, 1.0)) * 0.15
            + (1.0 - max(features.volatility_compression_ratio - 1.0, 0.0)) * 0.15
        )
        fake_breakout = clamp(abs(deviation) * 35.0 + max(features.volatility_compression_ratio - 1.0, 0.0) * 0.35)
        adjusted_edge = clamp(edge * (1.0 - fake_breakout * 0.35))
        if deviation <= 0 and features.order_flow_delta >= -0.10:
            action = "BUY"
        elif deviation > 0 and features.order_flow_delta <= 0.10:
            action = "SELL"
        else:
            action = "HOLD"
        regime_fit = 0.95 if regime.regime in {"TREND", "CHOP"} else 0.35
        liquidity_fit = clamp(market_state.liquidity_score * 0.75 + features.vwap_touch_quality_score * 0.25)
        history_score = self._history_score(strategy, historical_outcomes)
        confidence = confidence_from_components(
            features.confidence,
            regime.confidence,
            history_score,
            1.0 - fake_breakout,
        )
        return self._build_signal(strategy, action, market_state, adjusted_edge, regime_fit, liquidity_fit, confidence, history_score)

    def _liquidity_trap_reversal(
        self,
        market_state: MarketState,
        regime: RegimeAssessment,
        features: FeatureSet,
        historical_outcomes: dict[str, tuple[float, ...]],
    ) -> StrategySignal:
        strategy = "Liquidity Trap Reversal"
        imbalance_pressure = abs(features.liquidity_imbalance)
        reversal_pressure = abs(features.order_flow_delta)
        edge = clamp(
            imbalance_pressure * 0.35
            + reversal_pressure * 0.25
            + features.multi_touch_detection * 0.20
            + (1.0 - market_state.liquidity_score) * 0.20
        )
        if features.liquidity_imbalance <= -0.25 and features.order_flow_delta > 0.0:
            action = "BUY"
        elif features.liquidity_imbalance >= 0.25 and features.order_flow_delta < 0.0:
            action = "SELL"
        else:
            action = "HOLD"
        regime_fit = 0.85 if regime.regime in {"CHOP", "LOW_LIQUIDITY"} else 0.45
        liquidity_fit = clamp(0.45 + imbalance_pressure * 0.55)
        history_score = self._history_score(strategy, historical_outcomes)
        confidence = confidence_from_components(features.confidence, regime.confidence, history_score, imbalance_pressure)
        return self._build_signal(strategy, action, market_state, edge, regime_fit, liquidity_fit, confidence, history_score)

    def _momentum_breakout(
        self,
        market_state: MarketState,
        regime: RegimeAssessment,
        features: FeatureSet,
        historical_outcomes: dict[str, tuple[float, ...]],
    ) -> StrategySignal:
        strategy = "Momentum Breakout"
        compression_release = clamp(1.0 - min(features.volatility_compression_ratio, 1.0))
        directional_pressure = clamp(abs(features.angle_of_approach_to_vwap) * 0.6 + abs(features.order_flow_delta) * 0.4)
        edge = clamp(compression_release * 0.40 + directional_pressure * 0.35 + market_state.liquidity_score * 0.25)
        if regime.regime == "TREND" and features.angle_of_approach_to_vwap >= 0.10 and features.order_flow_delta >= 0.0:
            action = "BUY"
        elif regime.regime == "TREND" and features.angle_of_approach_to_vwap <= -0.10 and features.order_flow_delta <= 0.0:
            action = "SELL"
        else:
            action = "HOLD"
        regime_fit = 0.95 if regime.regime == "TREND" else 0.30
        liquidity_fit = clamp(market_state.liquidity_score * 0.80 + compression_release * 0.20)
        history_score = self._history_score(strategy, historical_outcomes)
        confidence = confidence_from_components(features.confidence, regime.confidence, history_score, compression_release)
        return self._build_signal(strategy, action, market_state, edge, regime_fit, liquidity_fit, confidence, history_score)

    def _mean_reversion_fade(
        self,
        market_state: MarketState,
        regime: RegimeAssessment,
        features: FeatureSet,
        historical_outcomes: dict[str, tuple[float, ...]],
    ) -> StrategySignal:
        strategy = "Mean Reversion Fade"
        distance = min(abs(features.vwap_deviation) * 20.0, 1.0)
        edge = clamp(distance * 0.45 + (1.0 - market_state.volatility * 3.0) * 0.20 + features.vwap_touch_quality_score * 0.35)
        if regime.regime == "CHOP" and features.vwap_deviation > 0.0:
            action = "SELL"
        elif regime.regime == "CHOP" and features.vwap_deviation < 0.0:
            action = "BUY"
        else:
            action = "HOLD"
        regime_fit = 0.90 if regime.regime == "CHOP" else 0.25
        liquidity_fit = clamp(market_state.liquidity_score * 0.60 + (1.0 - distance) * 0.40)
        history_score = self._history_score(strategy, historical_outcomes)
        confidence = confidence_from_components(features.confidence, regime.confidence, history_score, distance)
        return self._build_signal(strategy, action, market_state, edge, regime_fit, liquidity_fit, confidence, history_score)

    def select_signal(self, signals: Sequence[StrategySignal], strategy_weights: dict[str, float]) -> StrategySignal:
        ranked = sorted(
            signals,
            key=lambda signal: signal.expected_value * strategy_weights.get(signal.name, 1.0),
            reverse=True,
        )
        return ranked[0]
