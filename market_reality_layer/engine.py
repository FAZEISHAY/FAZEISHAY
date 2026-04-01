from __future__ import annotations

from core.contracts import MarketRealityAssessment, MarketState
from core.utils import clamp, confidence_from_components


class MarketRealityLayer:
    def assess(self, market_state: MarketState) -> MarketRealityAssessment:
        premarket_dislocation = clamp(
            abs(market_state.news_sentiment_score) * 0.4
            + (0.2 if market_state.session_phase == "PREMARKET" else 0.0)
            + min(market_state.spread_bps / 50.0, 1.0) * 0.4
        )
        opening_auction_volatility = clamp(
            market_state.volatility * 6.0
            if market_state.session_phase == "OPENING_AUCTION"
            else market_state.volatility * 2.0
        )
        closing_auction_volatility = clamp(
            market_state.volatility * 6.0
            if market_state.session_phase == "CLOSING_AUCTION"
            else market_state.volatility * 2.0
        )
        sec_filing_impact = clamp(market_state.sec_filing_intensity * 0.8 + abs(market_state.news_sentiment_score) * 0.2)
        liquidity_collapse = market_state.liquidity_score < 0.2 or market_state.order_book_depth < 50_000.0
        hidden_liquidity_score = clamp(
            float(market_state.metadata.get("hidden_liquidity_score", 0.0)) * 0.7
            + market_state.liquidity_score * 0.3
        )
        market_maker_pressure = clamp(
            min(market_state.spread_bps / 40.0, 1.0) * 0.5
            + market_state.volatility * 0.3
            + (0.2 if market_state.session_phase in {"OPENING_AUCTION", "CLOSING_AUCTION"} else 0.0)
        )
        adverse_selection_risk = clamp(
            market_maker_pressure * 0.45
            + (1.0 - hidden_liquidity_score) * 0.20
            + abs(market_state.news_sentiment_score) * 0.15
            + (0.20 if liquidity_collapse else 0.0)
        )
        time_of_day_spread_factor = 1.4 if market_state.session_phase in {"OPENING_AUCTION", "CLOSING_AUCTION"} else 1.0
        extreme_event = any(
            (
                market_state.halted,
                market_state.earnings_shock >= 0.8,
                market_state.sec_filing_intensity >= 0.8,
                liquidity_collapse,
                premarket_dislocation >= 0.8,
            )
        )
        regime_override = "NEWS_SHOCK" if extreme_event else None
        position_size_multiplier = 0.2 if extreme_event else 1.0
        confidence = confidence_from_components(
            market_state.confidence,
            1.0 - adverse_selection_risk,
            hidden_liquidity_score,
        )
        return MarketRealityAssessment(
            regime_override=regime_override,
            position_size_multiplier=position_size_multiplier,
            liquidity_collapse=liquidity_collapse,
            opening_auction_volatility=opening_auction_volatility,
            closing_auction_volatility=closing_auction_volatility,
            premarket_dislocation=premarket_dislocation,
            sec_filing_impact=sec_filing_impact,
            halted=market_state.halted,
            hidden_liquidity_score=hidden_liquidity_score,
            market_maker_pressure=market_maker_pressure,
            adverse_selection_risk=adverse_selection_risk,
            time_of_day_spread_factor=time_of_day_spread_factor,
            confidence=confidence,
        )
