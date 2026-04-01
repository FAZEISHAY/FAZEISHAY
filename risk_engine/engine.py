from __future__ import annotations

from core.config import EngineConfig
from core.contracts import MarketRealityAssessment, MarketState, PortfolioState, RiskAssessment
from core.utils import clamp, confidence_from_components


class RiskEngine:
    def __init__(self, config: EngineConfig | None = None) -> None:
        self.config = config or EngineConfig()

    def assess(
        self,
        market_state: MarketState,
        portfolio_state: PortfolioState,
        market_reality: MarketRealityAssessment,
    ) -> RiskAssessment:
        atr = max(
            market_state.high - market_state.low,
            abs(market_state.high - market_state.close_price),
            abs(market_state.low - market_state.close_price),
            market_state.price * 0.002,
        )
        raw_size = (
            portfolio_state.account_value * self.config.risk_percent_per_trade
        ) / (atr * self.config.atr_multiplier)
        raw_size *= market_reality.position_size_multiplier
        max_position_size = (
            portfolio_state.account_value * self.config.max_position_size_fraction
        ) / max(market_state.price, 1.0)
        position_size = min(raw_size, max_position_size)
        next_exposure = portfolio_state.gross_exposure + abs(position_size * market_state.price)
        max_daily_loss_ok = abs(portfolio_state.daily_pnl) <= portfolio_state.account_value * self.config.max_daily_loss_fraction
        max_exposure_ok = next_exposure <= portfolio_state.account_value
        correlation_bucket = market_state.symbol[:2]
        current_bucket_exposure = portfolio_state.correlation_groups.get(correlation_bucket, 0.0)
        correlation_risk_ok = (
            current_bucket_exposure + abs(position_size * market_state.price)
            <= portfolio_state.account_value * self.config.max_correlated_exposure_fraction
        )
        allowed = all((max_daily_loss_ok, max_exposure_ok, correlation_risk_ok, position_size > 0.0))
        risk_penalty = clamp(
            (0.0 if max_daily_loss_ok else 0.50)
            + (0.0 if max_exposure_ok else 0.30)
            + (0.0 if correlation_risk_ok else 0.20),
            0.0,
            1.0,
        )
        risk_score = clamp(1.0 - risk_penalty)
        confidence = confidence_from_components(portfolio_state.confidence, market_state.confidence, market_reality.confidence, risk_score)
        reason = "risk limits passed" if allowed else "risk rule blocked trade"
        return RiskAssessment(
            allowed=allowed,
            max_daily_loss_ok=max_daily_loss_ok,
            max_exposure_ok=max_exposure_ok,
            correlation_risk_ok=correlation_risk_ok,
            position_size=position_size,
            risk_penalty=risk_penalty,
            risk_score=risk_score,
            confidence=confidence,
            reason=reason,
        )
