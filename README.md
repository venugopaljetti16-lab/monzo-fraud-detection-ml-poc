# Monzo Fraud Detection ML POC

End-to-end fraud detection pipeline demonstrating the core ML lifecycle for financial crime prevention — from transaction feature engineering through anomaly scoring, threshold optimisation, and production drift monitoring.

## What It Demonstrates

| Capability | Implementation |
|---|---|
| Transaction feature engineering | Velocity (1h/24h), amount log-transform, foreign flag, unusual-hour flag |
| Statistical rule-based detector | Heuristic scoring across 6 fraud signals with configurable threshold |
| Isolation Forest (pure Python) | Zero-dependency implementation: random splits, path-length averaging, `_c(n)` normalisation |
| Threshold sweep & P/R optimisation | Evaluate F1, precision, recall across candidate thresholds to find the optimal operating point |
| Population Stability Index (PSI) | Detect distribution shift in fraud scores and features; trigger monitor/retrain alerts |
| Model drift monitoring | Baseline vs. current window comparison with severity classification |

## Architecture

```
features.py      — Transaction dataclass, feature extraction, feature vector encoding
detector.py      — StatisticalDetector, IsolationForestDetector, EvaluationResult, threshold_sweep
drift.py         — population_stability_index, DriftMonitor, DriftAlert
pipeline.py      — Wires everything together; synthetic data generation; end-to-end demo
tests/
  test_pipeline.py  — 38 unit + integration tests (pytest)
```

## Quick Start

```bash
pip install -r requirements.txt

# Run the full pipeline demo
python pipeline.py

# Run all tests
pytest tests/ -v
```

## Pipeline Output (sample)

```
Building Monzo fraud detection ML pipeline...

--- Generating synthetic transaction dataset ---
  Total transactions: 230 | Fraud: 30 | Normal: 200

--- Running detection pipeline ---

--- Evaluation Results ---
Statistical detector:  P=1.000  R=0.667  F1=0.800
Isolation Forest:      P=1.000  R=0.767  F1=0.868
Best threshold:        0.6 -> F1=0.868  P=1.000  R=0.767

--- Drift Check (simulating distribution shift) ---
  DRIFT ALERT [fraud_detector] anomaly_score: PSI=1.6649 (RETRAIN) | baseline_mean=0.4837 -> current_mean=0.7971
  DRIFT ALERT [fraud_detector] feature:amount_log: PSI=0.3961 (RETRAIN) | baseline_mean=4.4789 -> current_mean=3.9903
```

## Key Design Decisions

**PSI thresholds** — PSI < 0.1: stable; 0.1–0.2: monitor; > 0.2: retrain. These match industry-standard thresholds used in production fraud systems.

**Isolation Forest normalisation** — Uses the `_c(n)` correction factor (Euler-Mascheroni constant) for unbiased path-length averaging, matching the original Liu et al. (2008) formulation.

**Zero dependencies** — The entire ML pipeline runs with only the Python standard library, making it portable and auditable.

## Test Coverage

```
TestFeatureEngineering    (9 tests)  — amount_log, velocity, foreign flag, unusual hour, vector shape
TestStatisticalDetector   (5 tests)  — score range, legit vs fraud separation, prediction types
TestIsolationForest       (4 tests)  — fit/score, outlier > inlier, untrained default
TestEvaluationMetrics     (4 tests)  — perfect P/R, all FP, threshold sweep
TestDriftMonitor          (8 tests)  — PSI no-drift, significant drift, alert severity, message format
TestFullPipeline          (8 tests)  — end-to-end integration, fraud detection, drift baseline
```
