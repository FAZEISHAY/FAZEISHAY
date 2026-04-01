from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal


Action = Literal["BUY", "SELL", "HOLD", "NO_TRADE"]
Regime = Literal["TREND", "CHOP", "NEWS_SHOCK", "LOW_LIQUIDITY"]


@dataclass(frozen=True)
class MarketDataPoint:
    timestamp: float
    symbol: str
    price: float
    volume: float
    confidence: float
    source: str


@dataclass(frozen=True)
class MarketState:
    symbol: str
    timestamp: float
    price: float
    volume: float
    volatility: float
    order_book_depth: float
    news_sentiment_score: float
    liquidity_score: float
    spread_bps: float
    vwap: float
    high: float
    low: float
    open_price: float
    close_price: float
    session_phase: str
    halted: bool
    sec_filing_intensity: float
    earnings_shock: float
    confidence: float
    metadata: dict[str, float | str | bool] = field(default_factory=dict)


@dataclass(frozen=True)
class RegimeAssessment:
    regime: Regime
    confidence: float
    regime_mismatch: bool
    reason: str


@dataclass(frozen=True)
class FeatureSet:
    symbol: str
    timestamp: float
    vwap_deviation: float
    vwap_touch_quality_score: float
    multi_touch_detection: float
    angle_of_approach_to_vwap: float
    liquidity_imbalance: float
    order_flow_delta: float
    volatility_compression_ratio: float
    vwap_bounce_strength: float
    confidence: float


@dataclass(frozen=True)
class StrategySignal:
    name: str
    symbol: str
    timestamp: float
    action: Action
    edge: float
    expected_value: float
    regime_fit: float
    liquidity_fit: float
    confidence: float
    confidence_interval: tuple[float, float]
    p_value: float
    out_of_sample_score: float


@dataclass(frozen=True)
class GameTheoryAssessment:
    stop_hunt_probability: float
    liquidity_sweep_zones: float
    institutional_positioning: float
    retail_trap_detection: float
    adaptive_market_response: float
    game_score: float
    confidence: float


@dataclass(frozen=True)
class CausalityAssessment:
    causal_score: float
    noise_filter_score: float
    counterfactual_delta: float
    leading_validation: float
    lagging_validation: float
    correlation_only: bool
    confidence: float


@dataclass(frozen=True)
class ValidationAssessment:
    falsification_score: float
    false_positive_rate: float
    false_negative_rate: float
    structural_break_score: float
    confidence_interval_width: float
    significance_score: float
    multiple_hypothesis_penalty: float
    walk_forward_score: float
    out_of_sample_score: float
    statistical_validity: float
    microstructure_score: float
    adverse_selection_risk: float
    hidden_liquidity_score: float
    confidence: float


@dataclass(frozen=True)
class MarketRealityAssessment:
    regime_override: Regime | None
    position_size_multiplier: float
    liquidity_collapse: bool
    opening_auction_volatility: float
    closing_auction_volatility: float
    premarket_dislocation: float
    sec_filing_impact: float
    halted: bool
    hidden_liquidity_score: float
    market_maker_pressure: float
    adverse_selection_risk: float
    time_of_day_spread_factor: float
    confidence: float


@dataclass(frozen=True)
class ScoreAssessment:
    final_score: float
    threshold: float
    slippage_cost: float
    latency_cost: float
    risk_penalty: float
    expected_value: float
    confidence: float
    reason: str


@dataclass(frozen=True)
class DecisionAssessment:
    action: Action
    confidence: float
    reason: str


@dataclass(frozen=True)
class RiskAssessment:
    allowed: bool
    max_daily_loss_ok: bool
    max_exposure_ok: bool
    correlation_risk_ok: bool
    position_size: float
    risk_penalty: float
    risk_score: float
    confidence: float
    reason: str


@dataclass(frozen=True)
class ExecutionAssessment:
    execute: bool
    order_type: str
    slippage_cost: float
    latency_cost: float
    queue_position_impact: float
    order_book_delay: float
    maker_taker_edge: float
    fill_probability: float
    confidence: float
    reason: str


@dataclass(frozen=True)
class SafetyAssessment:
    safe_mode: bool
    overfitting_risk: float
    unstable_regime_risk: float
    drift_score: float
    alpha_decay_score: float
    confidence: float
    reason: str


@dataclass(frozen=True)
class MetaState:
    score_threshold: float
    strategy_weights: dict[str, float]
    exploration_arm: str
    confidence: float


@dataclass(frozen=True)
class Position:
    symbol: str
    quantity: float
    average_price: float


@dataclass(frozen=True)
class PortfolioState:
    account_value: float
    daily_pnl: float
    gross_exposure: float
    positions: tuple[Position, ...]
    strategy_outcomes: dict[str, tuple[float, ...]]
    signal_outcomes: dict[str, tuple[int, ...]]
    correlation_groups: dict[str, float]
    confidence: float


@dataclass(frozen=True)
class UnifiedDecisionState:
    symbol: str
    timestamp: float
    final_action: Action
    confidence: float
    risk_score: float
    expected_value: float
    regime: str
    causal_score: float
    game_theory_score: float
    microstructure_score: float
    execution_probability: float
    falsification_score: float
    statistical_validity: float
