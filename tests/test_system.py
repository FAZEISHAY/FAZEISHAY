from __future__ import annotations

import unittest
from types import SimpleNamespace

from core.config import EngineConfig
from core.orchestrator import Orchestrator
from data_layer.connectors import YahooFinanceConnector
from execution_engine.engine import ExecutionEngine
from market_reality_layer.engine import MarketRealityLayer
from runtime_loop.main import TradingRuntimeLoop
from strategies.engine import StrategyEngine


class TradingSystemTests(unittest.TestCase):
    def test_connector_rejects_low_confidence_data(self) -> None:
        connector = YahooFinanceConnector(
            transport=lambda symbol, ts: {
                "timestamp": ts,
                "symbol": symbol,
                "price": 100.0,
                "volume": 1_000_000.0,
                "confidence": 0.20,
            }
        )
        self.assertIsNone(connector.fetch("EQ0001", 1_700_000_000.0))

    def test_market_reality_forces_news_shock_on_extreme_event(self) -> None:
        loop = TradingRuntimeLoop()
        state = loop.build_market_state(
            "EQ0001",
            1_700_000_000.0,
            {
                "yahoo": {
                    "timestamp": 1_700_000_000.0,
                    "symbol": "EQ0001",
                    "price": 100.0,
                    "volume": 1_000_000.0,
                    "confidence": 0.9,
                },
                "alpha": {
                    "timestamp": 1_700_000_000.0,
                    "symbol": "EQ0001",
                    "price": 140.0,
                    "volume": 1_500_000.0,
                    "confidence": 0.9,
                },
                "news": {
                    "timestamp": 1_700_000_000.0,
                    "symbol": "EQ0001",
                    "price": 1.0,
                    "volume": 1.0,
                    "confidence": 0.95,
                    "sentiment": 1.0,
                },
            },
        )
        extreme_state = state.__class__(**{**state.__dict__, "halted": True})
        assessment = MarketRealityLayer().assess(extreme_state)
        self.assertEqual(assessment.regime_override, "NEWS_SHOCK")
        self.assertAlmostEqual(assessment.position_size_multiplier, 0.2)

    def test_execution_blocks_low_fill_probability(self) -> None:
        loop = TradingRuntimeLoop(EngineConfig())
        result = loop.run_tick("EQ0001", 1_700_000_000.0)
        signal = StrategyEngine().select_signal(
            [SimpleNamespace(**payload) for payload in result["bundle"]["signals"]],
            result["meta_state"]["strategy_weights"],
        )
        state = loop.build_market_state(
            "EQ0002",
            1_700_000_000.0,
            {
                "yahoo": {
                    "timestamp": 1_700_000_000.0,
                    "symbol": "EQ0002",
                    "price": 20.0,
                    "volume": 100_000.0,
                    "confidence": 0.9,
                },
                "alpha": {
                    "timestamp": 1_700_000_000.0,
                    "symbol": "EQ0002",
                    "price": 21.0,
                    "volume": 100_000.0,
                    "confidence": 0.9,
                },
                "news": {
                    "timestamp": 1_700_000_000.0,
                    "symbol": "EQ0002",
                    "price": 0.0,
                    "volume": 1.0,
                    "confidence": 0.9,
                    "sentiment": 0.0,
                },
            },
        )
        stress_state = state.__class__(**{**state.__dict__, "liquidity_score": 0.05, "spread_bps": 50.0})
        reality = MarketRealityLayer().assess(stress_state)
        risk = loop.orchestrator.risk_engine.assess(stress_state, loop.portfolio_state, reality)
        execution = ExecutionEngine().assess(signal, stress_state, reality, risk)
        self.assertFalse(execution.execute)
        self.assertLess(execution.fill_probability, 0.65)

    def test_orchestrator_flags_missing_confidence(self) -> None:
        orchestrator = Orchestrator()
        self.assertFalse(orchestrator.validate_confidence_bundle([SimpleNamespace(), SimpleNamespace(confidence=0.5)]))

    def test_runtime_loop_returns_unified_decision_schema(self) -> None:
        result = TradingRuntimeLoop().run_tick("EQ0001", 1_700_000_000.0)
        decision = result["decision"]
        self.assertEqual(
            set(decision.keys()),
            {
                "symbol",
                "timestamp",
                "final_action",
                "confidence",
                "risk_score",
                "expected_value",
                "regime",
                "causal_score",
                "game_theory_score",
                "microstructure_score",
                "execution_probability",
                "falsification_score",
                "statistical_validity",
            },
        )
        self.assertIn(decision["final_action"], {"BUY", "SELL", "HOLD", "NO_TRADE"})


if __name__ == "__main__":
    unittest.main()
