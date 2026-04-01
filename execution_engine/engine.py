from __future__ import annotations

from core.config import EngineConfig
from core.contracts import ExecutionAssessment, MarketRealityAssessment, MarketState, RiskAssessment, StrategySignal
from core.utils import clamp, confidence_from_components


class ExecutionEngine:
    def __init__(self, config: EngineConfig | None = None) -> None:
        self.config = config or EngineConfig()

    def assess(
        self,
        signal: StrategySignal,
        market_state: MarketState,
        market_reality: MarketRealityAssessment,
        risk_assessment: RiskAssessment,
    ) -> ExecutionAssessment:
        order_type = self._select_order_type(signal.name, market_state)
        queue_position_impact = clamp(
            (1.0 - market_state.liquidity_score) * 0.45
            + min(market_state.spread_bps / 40.0, 1.0) * 0.35
            + market_reality.market_maker_pressure * 0.20
        )
        order_book_delay = clamp(
            (1.0 - market_state.liquidity_score) * 0.40
            + market_reality.time_of_day_spread_factor * 0.15
            + (0.20 if market_state.session_phase in {"OPENING_AUCTION", "CLOSING_AUCTION"} else 0.05)
        )
        maker_taker_edge = clamp(
            (0.65 if order_type == "limit" else 0.45 if order_type == "IOC" else 0.40)
            - market_reality.market_maker_pressure * 0.20
            - market_reality.adverse_selection_risk * 0.15
        )
        fill_probability = clamp(
            market_state.liquidity_score * 0.35
            + (1.0 - queue_position_impact) * 0.20
            + (1.0 - order_book_delay) * 0.15
            + maker_taker_edge * 0.15
            + risk_assessment.risk_score * 0.15
        )
        slippage_cost = clamp(
            min(market_state.spread_bps / 100.0, 1.0) * 0.10
            + queue_position_impact * 0.08
            + market_reality.adverse_selection_risk * 0.07,
            0.0,
            0.35,
        )
        latency_cost = clamp(
            order_book_delay * 0.10 + market_reality.time_of_day_spread_factor * 0.02,
            0.0,
            0.20,
        )
        execute = (
            risk_assessment.allowed
            and not market_state.halted
            and fill_probability >= self.config.fill_probability_threshold
            and signal.action in {"BUY", "SELL"}
        )
        reason = "execution ready" if execute else "fill probability or hard block prevented execution"
        confidence = confidence_from_components(
            market_state.confidence,
            risk_assessment.confidence,
            fill_probability,
            1.0 - market_reality.adverse_selection_risk,
        )
        return ExecutionAssessment(
            execute=execute,
            order_type=order_type,
            slippage_cost=slippage_cost,
            latency_cost=latency_cost,
            queue_position_impact=queue_position_impact,
            order_book_delay=order_book_delay,
            maker_taker_edge=maker_taker_edge,
            fill_probability=fill_probability,
            confidence=confidence,
            reason=reason,
        )

    def _select_order_type(self, strategy_name: str, market_state: MarketState) -> str:
        if strategy_name == "Momentum Breakout":
            return "IOC" if market_state.session_phase == "REGULAR" else "stop"
        if strategy_name in {"VWAP Bounce / Rejection", "Mean Reversion Fade"}:
            return "limit"
        return "market" if market_state.volatility > 0.10 else "limit"
