from __future__ import annotations

from core.config import EngineConfig
from core.contracts import DecisionAssessment, RegimeAssessment, ScoreAssessment, StrategySignal
from core.utils import confidence_from_components


class DecisionEngine:
    def __init__(self, config: EngineConfig | None = None) -> None:
        self.config = config or EngineConfig()

    def decide(
        self,
        signal: StrategySignal,
        score: ScoreAssessment,
        regime: RegimeAssessment,
    ) -> DecisionAssessment:
        confidence = confidence_from_components(signal.confidence, score.confidence, regime.confidence)
        if score.final_score < score.threshold:
            return DecisionAssessment("NO_TRADE", confidence, "final score below threshold")
        if confidence < self.config.decision_confidence_threshold:
            return DecisionAssessment("NO_TRADE", confidence, "decision confidence below hard floor")
        if regime.regime_mismatch:
            return DecisionAssessment("NO_TRADE", confidence, "regime mismatch detected")
        return DecisionAssessment(signal.action, confidence, "decision accepted by hard rules")
