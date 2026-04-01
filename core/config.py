from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class EngineConfig:
    universe_refresh_seconds: int = 24 * 60 * 60
    min_universe_size: int = 2000
    max_universe_size: int = 10000
    data_confidence_threshold: float = 0.6
    decision_confidence_threshold: float = 0.7
    default_score_threshold: float = 0.18
    max_daily_loss_fraction: float = 0.03
    max_position_size_fraction: float = 0.10
    max_correlated_exposure_fraction: float = 0.35
    risk_percent_per_trade: float = 0.01
    atr_multiplier: float = 2.0
    fill_probability_threshold: float = 0.65
    safe_mode_uncertainty: float = 0.45
    paper_trading: bool = True
    bootstrap_universe_prefix: str = "EQ"
    strategy_names: tuple[str, ...] = field(
        default=(
            "VWAP Bounce / Rejection",
            "Liquidity Trap Reversal",
            "Momentum Breakout",
            "Mean Reversion Fade",
        )
    )
