from __future__ import annotations

from collections.abc import Sequence

from core.contracts import MarketState, RegimeAssessment
from core.utils import clamp, confidence_from_components, safe_div, slope, stdev


class RegimeDetector:
    def assess(
        self,
        market_state: MarketState,
        price_window: Sequence[float],
        override: str | None = None,
    ) -> RegimeAssessment:
        if override is not None:
            return RegimeAssessment(override, 1.0, False, "market reality override applied")
        prices = list(price_window) or [market_state.price]
        trend_strength = abs(slope(prices)) / max(stdev(prices), market_state.price * 0.001, 1e-6)
        news_intensity = max(
            abs(market_state.news_sentiment_score),
            market_state.earnings_shock,
            market_state.sec_filing_intensity,
        )
        if market_state.halted or news_intensity >= 0.8:
            regime = "NEWS_SHOCK"
        elif market_state.liquidity_score < 0.3 or market_state.order_book_depth < 100_000.0:
            regime = "LOW_LIQUIDITY"
        elif trend_strength >= 0.8 and market_state.volatility <= 0.12:
            regime = "TREND"
        else:
            regime = "CHOP"
        mismatch_anchor = safe_div(abs(market_state.price - market_state.close_price), market_state.price, 0.0)
        regime_mismatch = regime == "TREND" and mismatch_anchor < 0.001 and market_state.volatility > 0.08
        confidence = confidence_from_components(
            market_state.confidence,
            clamp(trend_strength / 1.5),
            1.0 - min(news_intensity, 1.0) if regime != "NEWS_SHOCK" else min(news_intensity, 1.0),
        )
        return RegimeAssessment(regime, confidence, regime_mismatch, f"regime classified as {regime}")
