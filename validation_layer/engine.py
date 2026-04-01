from __future__ import annotations

from collections.abc import Sequence

from core.contracts import (
    MarketRealityAssessment,
    MarketState,
    PortfolioState,
    StrategySignal,
    ValidationAssessment,
)
from core.utils import clamp, confidence_from_components, mean, slope


class ValidationEngine:
    def assess(
        self,
        signals: Sequence[StrategySignal],
        chosen_signal: StrategySignal,
        portfolio_state: PortfolioState,
        market_state: MarketState,
        market_reality: MarketRealityAssessment,
    ) -> ValidationAssessment:
        outcomes = portfolio_state.signal_outcomes.get(chosen_signal.name, ())
        success_rate = mean(outcomes, 0.55)
        false_positive_rate = clamp(1.0 - success_rate)
        false_negative_rate = clamp(max(0.0, 0.50 - success_rate))
        strategy_history = list(portfolio_state.strategy_outcomes.get(chosen_signal.name, ()))
        trend_drift = -slope(strategy_history[-12:]) if len(strategy_history) >= 3 else 0.0
        structural_break_score = clamp(
            max(0.0, trend_drift) * 8.0
            + false_positive_rate * 0.35
            + (0.25 if market_state.volatility > 0.12 else 0.0)
            + (0.20 if market_reality.regime_override == "NEWS_SHOCK" else 0.0)
        )
        confidence_interval_width = mean(
            [signal.confidence_interval[1] - signal.confidence_interval[0] for signal in signals],
            0.30,
        )
        base_significance = mean([1.0 - (signal.p_value * 2.0) for signal in signals], 0.5)
        multiple_hypothesis_penalty = clamp(len(signals) / 20.0)
        significance_score = clamp(base_significance - multiple_hypothesis_penalty * 0.20)
        walk_forward_score = clamp(mean([signal.out_of_sample_score for signal in signals], 0.55))
        out_of_sample_score = walk_forward_score
        falsification_score = clamp(
            (1.0 - false_positive_rate) * 0.50
            + (1.0 - false_negative_rate) * 0.15
            + (1.0 - structural_break_score) * 0.35
        )
        adverse_selection_risk = clamp(
            market_reality.adverse_selection_risk * 0.60
            + min(market_state.spread_bps / 35.0, 1.0) * 0.25
            + (0.15 if market_state.session_phase in {"OPENING_AUCTION", "CLOSING_AUCTION"} else 0.0)
        )
        microstructure_score = clamp(
            (1.0 - adverse_selection_risk) * 0.40
            + market_reality.hidden_liquidity_score * 0.20
            + (1.0 - market_reality.market_maker_pressure) * 0.20
            + (1.0 - min(market_state.spread_bps / 25.0, 1.0)) * 0.20
        )
        statistical_validity = clamp(
            (1.0 - confidence_interval_width) * 0.20
            + significance_score * 0.30
            + walk_forward_score * 0.25
            + falsification_score * 0.15
            + microstructure_score * 0.10
        )
        confidence = confidence_from_components(
            chosen_signal.confidence,
            statistical_validity,
            falsification_score,
            1.0 - multiple_hypothesis_penalty * 0.4,
        )
        return ValidationAssessment(
            falsification_score=falsification_score,
            false_positive_rate=false_positive_rate,
            false_negative_rate=false_negative_rate,
            structural_break_score=structural_break_score,
            confidence_interval_width=confidence_interval_width,
            significance_score=significance_score,
            multiple_hypothesis_penalty=multiple_hypothesis_penalty,
            walk_forward_score=walk_forward_score,
            out_of_sample_score=out_of_sample_score,
            statistical_validity=statistical_validity,
            microstructure_score=microstructure_score,
            adverse_selection_risk=adverse_selection_risk,
            hidden_liquidity_score=market_reality.hidden_liquidity_score,
            confidence=confidence,
        )
