from __future__ import annotations

from collections.abc import Sequence

from causality_engine.engine import CausalityEngine
from core.config import EngineConfig
from core.contracts import (
    CausalityAssessment,
    DecisionAssessment,
    ExecutionAssessment,
    GameTheoryAssessment,
    MarketRealityAssessment,
    MarketState,
    MetaState,
    PortfolioState,
    RegimeAssessment,
    RiskAssessment,
    SafetyAssessment,
    ScoreAssessment,
    StrategySignal,
    UnifiedDecisionState,
    ValidationAssessment,
)
from core.decision_engine import DecisionEngine
from core.utils import confidence_from_components
from execution_engine.engine import ExecutionEngine
from feature_engine.engine import FeatureEngine
from game_theory_engine.engine import GameTheoryEngine
from market_reality_layer.engine import MarketRealityLayer
from meta_optimizer.engine import MetaOptimizer
from regime_detector.engine import RegimeDetector
from risk_engine.engine import RiskEngine
from safety_engine.engine import SafetyEngine
from scoring_engine.engine import ScoringEngine
from strategies.engine import StrategyEngine
from validation_layer.engine import ValidationEngine


class Orchestrator:
    def __init__(self, config: EngineConfig | None = None) -> None:
        self.config = config or EngineConfig()
        self.market_reality_layer = MarketRealityLayer()
        self.regime_detector = RegimeDetector()
        self.feature_engine = FeatureEngine()
        self.strategy_engine = StrategyEngine()
        self.game_theory_engine = GameTheoryEngine()
        self.causality_engine = CausalityEngine()
        self.validation_engine = ValidationEngine()
        self.meta_optimizer = MetaOptimizer(self.config)
        self.scoring_engine = ScoringEngine()
        self.decision_engine = DecisionEngine(self.config)
        self.risk_engine = RiskEngine(self.config)
        self.execution_engine = ExecutionEngine(self.config)
        self.safety_engine = SafetyEngine(self.config)

    def validate_confidence_bundle(self, bundle: Sequence[object]) -> bool:
        for item in bundle:
            if item is None or not hasattr(item, "confidence") or getattr(item, "confidence") is None:
                return False
        return True

    def process_market_state(
        self,
        market_state: MarketState,
        price_window: Sequence[float],
        volume_window: Sequence[float],
        portfolio_state: PortfolioState,
        meta_state: MetaState | None,
    ) -> tuple[UnifiedDecisionState, dict[str, object]]:
        market_reality = self.market_reality_layer.assess(market_state)
        regime = self.regime_detector.assess(market_state, price_window, market_reality.regime_override)
        features = self.feature_engine.compute(market_state, price_window, volume_window)
        effective_meta_state = meta_state or self.meta_optimizer.optimize(
            portfolio_state, None, market_state.timestamp
        )
        signals = self.strategy_engine.evaluate(
            market_state, regime, features, portfolio_state.strategy_outcomes
        )
        chosen_signal = self.strategy_engine.select_signal(
            signals, effective_meta_state.strategy_weights
        )
        game_theory = self.game_theory_engine.assess(market_state, regime, features)
        causality = self.causality_engine.assess(market_state, features, chosen_signal, signals)
        validation = self.validation_engine.assess(
            signals, chosen_signal, portfolio_state, market_state, market_reality
        )
        score = self.scoring_engine.score(
            chosen_signal,
            game_theory,
            causality,
            validation,
            market_state,
            market_reality,
            effective_meta_state,
            portfolio_state,
        )
        decision = self.decision_engine.decide(chosen_signal, score, regime)
        risk = self.risk_engine.assess(market_state, portfolio_state, market_reality)
        execution = self.execution_engine.assess(chosen_signal, market_state, market_reality, risk)
        safety = self.safety_engine.assess(portfolio_state, regime, validation, effective_meta_state)
        final_decision = self._resolve(
            market_state=market_state,
            regime=regime,
            chosen_signal=chosen_signal,
            game_theory=game_theory,
            causality=causality,
            validation=validation,
            score=score,
            decision=decision,
            risk=risk,
            execution=execution,
            safety=safety,
            meta_state=effective_meta_state,
            market_reality=market_reality,
        )
        bundle = {
            "market_reality": market_reality,
            "regime": regime,
            "features": features,
            "signals": signals,
            "chosen_signal": chosen_signal,
            "game_theory": game_theory,
            "causality": causality,
            "validation": validation,
            "score": score,
            "decision": decision,
            "risk": risk,
            "execution": execution,
            "safety": safety,
            "meta_state": effective_meta_state,
        }
        return final_decision, bundle

    def _resolve(
        self,
        market_state: MarketState,
        regime: RegimeAssessment,
        chosen_signal: StrategySignal,
        game_theory: GameTheoryAssessment,
        causality: CausalityAssessment,
        validation: ValidationAssessment,
        score: ScoreAssessment,
        decision: DecisionAssessment,
        risk: RiskAssessment,
        execution: ExecutionAssessment,
        safety: SafetyAssessment,
        meta_state: MetaState,
        market_reality: MarketRealityAssessment,
    ) -> UnifiedDecisionState:
        if not self.validate_confidence_bundle(
            [
                market_state,
                regime,
                chosen_signal,
                game_theory,
                causality,
                validation,
                score,
                decision,
                risk,
                execution,
                safety,
                meta_state,
                market_reality,
            ]
        ):
            return self._no_trade(
                market_state, regime, validation, causality, game_theory, risk, execution
            )
        if safety.safe_mode or not risk.allowed:
            return self._no_trade(
                market_state, regime, validation, causality, game_theory, risk, execution
            )
        if validation.statistical_validity < 0.60 or validation.falsification_score < 0.55:
            return self._no_trade(
                market_state, regime, validation, causality, game_theory, risk, execution
            )
        if (
            market_reality.halted
            or market_reality.adverse_selection_risk > 0.75
            or validation.microstructure_score < 0.45
        ):
            return self._no_trade(
                market_state, regime, validation, causality, game_theory, risk, execution
            )
        if causality.correlation_only or causality.causal_score < 0.55:
            return self._no_trade(
                market_state, regime, validation, causality, game_theory, risk, execution
            )
        if self._has_unresolved_conflict(decision.action, chosen_signal.action, game_theory, causality):
            return self._no_trade(
                market_state, regime, validation, causality, game_theory, risk, execution
            )
        if decision.action == "NO_TRADE" or not execution.execute:
            return self._no_trade(
                market_state, regime, validation, causality, game_theory, risk, execution
            )
        confidence = confidence_from_components(
            decision.confidence,
            score.confidence,
            risk.confidence,
            execution.confidence,
            validation.confidence,
        )
        return UnifiedDecisionState(
            symbol=market_state.symbol,
            timestamp=market_state.timestamp,
            final_action=decision.action,
            confidence=confidence,
            risk_score=risk.risk_score,
            expected_value=score.expected_value,
            regime=regime.regime,
            causal_score=causality.causal_score,
            game_theory_score=game_theory.game_score,
            microstructure_score=validation.microstructure_score,
            execution_probability=execution.fill_probability,
            falsification_score=validation.falsification_score,
            statistical_validity=validation.statistical_validity,
        )

    def _has_unresolved_conflict(
        self,
        decision_action: str,
        signal_action: str,
        game_theory: GameTheoryAssessment,
        causality: CausalityAssessment,
    ) -> bool:
        if decision_action != signal_action and decision_action != "NO_TRADE":
            return True
        game_direction = (
            "BUY"
            if game_theory.institutional_positioning >= 0.60
            else "SELL"
            if game_theory.institutional_positioning <= 0.40
            else "HOLD"
        )
        causal_direction = (
            "BUY"
            if causality.counterfactual_delta > 0.02
            else "SELL"
            if causality.counterfactual_delta < -0.02
            else "HOLD"
        )
        actionable = decision_action in {"BUY", "SELL"}
        return actionable and any(
            direction not in {decision_action, "HOLD"} for direction in (game_direction, causal_direction)
        )

    def _no_trade(
        self,
        market_state: MarketState,
        regime: RegimeAssessment,
        validation: ValidationAssessment,
        causality: CausalityAssessment,
        game_theory: GameTheoryAssessment,
        risk: RiskAssessment,
        execution: ExecutionAssessment,
    ) -> UnifiedDecisionState:
        confidence = confidence_from_components(
            validation.confidence,
            causality.confidence,
            game_theory.confidence,
            risk.confidence,
            execution.confidence,
        )
        return UnifiedDecisionState(
            symbol=market_state.symbol,
            timestamp=market_state.timestamp,
            final_action="NO_TRADE",
            confidence=confidence,
            risk_score=risk.risk_score,
            expected_value=0.0,
            regime=regime.regime,
            causal_score=causality.causal_score,
            game_theory_score=game_theory.game_score,
            microstructure_score=validation.microstructure_score,
            execution_probability=execution.fill_probability,
            falsification_score=validation.falsification_score,
            statistical_validity=validation.statistical_validity,
        )
