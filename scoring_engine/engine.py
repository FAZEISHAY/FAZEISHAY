from __future__ import annotations

from core.contracts import (
    CausalityAssessment,
    GameTheoryAssessment,
    MarketRealityAssessment,
    MarketState,
    MetaState,
    PortfolioState,
    ScoreAssessment,
    StrategySignal,
    ValidationAssessment,
)
from core.utils import clamp, confidence_from_components, safe_div


class ScoringEngine:
    def score(
        self,
        signal: StrategySignal,
        game_theory: GameTheoryAssessment,
        causality: CausalityAssessment,
        validation: ValidationAssessment,
        market_state: MarketState,
        market_reality: MarketRealityAssessment,
        meta_state: MetaState,
        portfolio_state: PortfolioState,
    ) -> ScoreAssessment:
        edge_term = (
            signal.edge
            * game_theory.game_score
            * causality.causal_score
            * signal.regime_fit
            * signal.liquidity_fit
            * signal.confidence
        )
        slippage_cost = clamp(
            (market_state.spread_bps / 100.0) * 0.10 * market_reality.time_of_day_spread_factor
            + validation.adverse_selection_risk * 0.05,
            0.0,
            0.25,
        )
        latency_ms = float(market_state.metadata.get("latency_ms", 25.0))
        latency_cost = clamp(
            (latency_ms / 1000.0) * market_state.volatility * 1.5 + market_reality.market_maker_pressure * 0.05,
            0.0,
            0.20,
        )
        exposure_ratio = safe_div(portfolio_state.gross_exposure, max(portfolio_state.account_value, 1.0), 0.0)
        risk_penalty = clamp(exposure_ratio * 0.25 + validation.structural_break_score * 0.10, 0.0, 0.25)
        final_score = edge_term - (slippage_cost + latency_cost + risk_penalty)
        confidence = confidence_from_components(
            signal.confidence,
            game_theory.confidence,
            causality.confidence,
            validation.confidence,
            meta_state.confidence,
        )
        expected_value = signal.expected_value * validation.statistical_validity * (1.0 - validation.adverse_selection_risk)
        return ScoreAssessment(
            final_score=final_score,
            threshold=meta_state.score_threshold,
            slippage_cost=slippage_cost,
            latency_cost=latency_cost,
            risk_penalty=risk_penalty,
            expected_value=expected_value,
            confidence=confidence,
            reason="deterministic score from edge, validation, and execution frictions",
        )
