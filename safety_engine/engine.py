from __future__ import annotations

from core.config import EngineConfig
from core.contracts import MetaState, PortfolioState, RegimeAssessment, SafetyAssessment, ValidationAssessment
from core.utils import clamp, confidence_from_components, mean, slope


class SafetyEngine:
    def __init__(self, config: EngineConfig | None = None) -> None:
        self.config = config or EngineConfig()

    def assess(
        self,
        portfolio_state: PortfolioState,
        regime: RegimeAssessment,
        validation: ValidationAssessment,
        meta_state: MetaState,
    ) -> SafetyAssessment:
        outcomes = [outcome for history in portfolio_state.strategy_outcomes.values() for outcome in history]
        drift_score = clamp(max(0.0, -slope(outcomes[-20:])) * 10.0 + (1.0 - validation.walk_forward_score) * 0.35)
        alpha_decay_score = clamp(max(0.0, -mean(outcomes[-20:], 0.0)) * 10.0 + (1.0 - validation.out_of_sample_score) * 0.30)
        overfitting_risk = clamp(validation.multiple_hypothesis_penalty * 0.40 + (1.0 - validation.out_of_sample_score) * 0.60)
        unstable_regime_risk = clamp(
            (0.80 if regime.regime in {"NEWS_SHOCK", "LOW_LIQUIDITY"} else 0.20)
            + validation.structural_break_score * 0.20
        )
        safe_mode = any(
            (
                overfitting_risk >= 0.70,
                unstable_regime_risk >= 0.80,
                drift_score >= 0.70,
                alpha_decay_score >= 0.75,
                validation.statistical_validity < 0.55,
                meta_state.confidence < self.config.safe_mode_uncertainty,
            )
        )
        confidence = confidence_from_components(
            portfolio_state.confidence,
            validation.confidence,
            1.0 - overfitting_risk,
            1.0 - drift_score,
        )
        reason = "safe mode active" if safe_mode else "safety checks passed"
        return SafetyAssessment(
            safe_mode=safe_mode,
            overfitting_risk=overfitting_risk,
            unstable_regime_risk=unstable_regime_risk,
            drift_score=drift_score,
            alpha_decay_score=alpha_decay_score,
            confidence=confidence,
            reason=reason,
        )
