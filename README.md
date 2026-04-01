# FAZEISHAY

Deterministic institutional-style AI day-trading engine scaffolded as a modular, event-driven execution system.

## Modules

- `data_layer/`: market and news connectors plus universe maintenance
- `market_reality_layer/`: earnings, SEC filing, halt, session, and liquidity constraints
- `causality_engine/`: cause-effect validation and correlation rejection
- `game_theory_engine/`: institutional/retail positioning and stop-hunt modeling
- `feature_engine/`: VWAP and microstructure-derived features
- `scoring_engine/`: deterministic final score calculation
- `regime_detector/`: TREND / CHOP / NEWS_SHOCK / LOW_LIQUIDITY classification
- `risk_engine/`: loss, exposure, correlation, and position sizing checks
- `execution_engine/`: order-type selection, fill probability, and slippage/latency model
- `portfolio_engine/`: PnL, exposure, and outcome memory updates
- `safety_engine/`: SAFE_MODE, overfitting, drift, and instability detection
- `meta_optimizer/`: threshold tuning, strategy decay/reinforcement, and A/B arm selection
- `validation_layer/`: falsification, significance, walk-forward, and microstructure truth validation
- `core/orchestrator.py`: single-brain aggregation and conflict resolution
- `runtime_loop/main.py`: strict runtime execution loop

## Run a single deterministic tick

```bash
python -m runtime_loop.main
```

## Run targeted tests

```bash
python -m unittest discover -s tests -p 'test_*.py'
```
