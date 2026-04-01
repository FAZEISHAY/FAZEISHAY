from __future__ import annotations

from core.config import EngineConfig
from core.contracts import MetaState, PortfolioState
from core.utils import clamp, confidence_from_components, mean


class MetaOptimizer:
    def __init__(self, config: EngineConfig | None = None) -> None:
        self.config = config or EngineConfig()

    def optimize(
        self,
        portfolio_state: PortfolioState,
        previous_state: MetaState | None,
        timestamp: float,
    ) -> MetaState:
        all_outcomes = [outcome for history in portfolio_state.strategy_outcomes.values() for outcome in history]
        aggregate_performance = mean(all_outcomes, 0.0)
        base_threshold = previous_state.score_threshold if previous_state is not None else self.config.default_score_threshold
        score_threshold = clamp(
            base_threshold + max(0.0, -aggregate_performance) * 0.10 - max(0.0, aggregate_performance) * 0.04,
            0.05,
            0.50,
        )
        strategy_weights: dict[str, float] = {}
        for strategy_name in self.config.strategy_names:
            history = portfolio_state.strategy_outcomes.get(strategy_name, ())
            history_score = mean(history[-20:], 0.0)
            weight = clamp(0.70 + history_score * 12.0, 0.20, 1.50)
            strategy_weights[strategy_name] = weight
        exploration_arm = "treatment" if int(timestamp // 300) % 2 else "control"
        confidence = confidence_from_components(
            portfolio_state.confidence,
            1.0 - max(0.0, -aggregate_performance),
            0.70 if previous_state is None else previous_state.confidence,
        )
        return MetaState(
            score_threshold=score_threshold,
            strategy_weights=strategy_weights,
            exploration_arm=exploration_arm,
            confidence=confidence,
        )
