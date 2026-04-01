from __future__ import annotations

from dataclasses import replace

from core.contracts import (
    ExecutionAssessment,
    PortfolioState,
    Position,
    RiskAssessment,
    StrategySignal,
    UnifiedDecisionState,
)


class PortfolioEngine:
    def bootstrap(self, account_value: float = 1_000_000.0) -> PortfolioState:
        return PortfolioState(
            account_value=account_value,
            daily_pnl=0.0,
            gross_exposure=0.0,
            positions=(),
            strategy_outcomes={},
            signal_outcomes={},
            correlation_groups={},
            confidence=1.0,
        )

    def post_trade_update(
        self,
        portfolio_state: PortfolioState,
        decision: UnifiedDecisionState,
        signal: StrategySignal,
        execution: ExecutionAssessment,
        risk: RiskAssessment,
        market_price: float,
    ) -> tuple[PortfolioState, dict[str, float | str | bool]]:
        executed = execution.execute and decision.final_action in {"BUY", "SELL"}
        direction = 1.0 if decision.final_action == "BUY" else -1.0 if decision.final_action == "SELL" else 0.0
        trade_notional = risk.position_size * market_price if executed else 0.0
        realized_edge = decision.expected_value * execution.fill_probability - execution.slippage_cost - execution.latency_cost
        trade_pnl = direction * trade_notional * realized_edge * 0.01 if executed else 0.0
        updated_positions = list(portfolio_state.positions)
        if executed:
            updated_positions.append(Position(signal.symbol, direction * risk.position_size, market_price))
        updated_strategy_outcomes = dict(portfolio_state.strategy_outcomes)
        updated_signal_outcomes = dict(portfolio_state.signal_outcomes)
        strategy_history = list(updated_strategy_outcomes.get(signal.name, ()))
        strategy_history.append(trade_pnl / max(portfolio_state.account_value, 1.0))
        updated_strategy_outcomes[signal.name] = tuple(strategy_history[-100:])
        signal_history = list(updated_signal_outcomes.get(signal.name, ()))
        signal_history.append(1 if trade_pnl > 0.0 else 0)
        updated_signal_outcomes[signal.name] = tuple(signal_history[-100:])
        updated_correlation_groups = dict(portfolio_state.correlation_groups)
        correlation_bucket = signal.symbol[:2]
        updated_correlation_groups[correlation_bucket] = updated_correlation_groups.get(correlation_bucket, 0.0) + abs(trade_notional)
        next_state = replace(
            portfolio_state,
            daily_pnl=portfolio_state.daily_pnl + trade_pnl,
            gross_exposure=portfolio_state.gross_exposure + abs(trade_notional),
            positions=tuple(updated_positions),
            strategy_outcomes=updated_strategy_outcomes,
            signal_outcomes=updated_signal_outcomes,
            correlation_groups=updated_correlation_groups,
        )
        log_entry = {
            "symbol": signal.symbol,
            "executed": executed,
            "final_action": decision.final_action,
            "trade_pnl": trade_pnl,
            "expected_value": decision.expected_value,
            "fill_probability": execution.fill_probability,
        }
        return next_state, log_entry
