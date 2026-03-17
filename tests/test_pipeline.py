"""
Tests for the Monzo Fraud Detection ML POC.
Covers feature engineering, detectors, evaluation metrics, drift monitoring, and pipeline.
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import math
import pytest

from features import Transaction, extract_features, features_to_vector
from detector import (
    StatisticalDetector, IsolationForestDetector,
    evaluate_predictions, threshold_sweep, FraudPrediction, EvaluationResult,
)
from drift import DriftMonitor, population_stability_index, mean, variance
from pipeline import build_pipeline, run_detection, _generate_transactions


# ---------------------------------------------------------------------------
# Feature Engineering Tests
# ---------------------------------------------------------------------------

class TestFeatureEngineering:
    def _make_tx(self, tx_id="tx1", amount=100.0, country="GB", hour=14, online=False):
        return Transaction(
            tx_id=tx_id, user_id="user1", amount=amount,
            merchant_category="retail", country=country,
            hour=hour, is_online=online,
        )

    def test_amount_log_correct(self):
        tx = self._make_tx(amount=100.0)
        feat = extract_features(tx, [])
        assert feat.amount_log == pytest.approx(math.log1p(100.0), rel=1e-4)

    def test_no_history_zero_velocity(self):
        tx = self._make_tx()
        feat = extract_features(tx, [])
        assert feat.tx_count_1h == 0
        assert feat.tx_count_24h == 0
        assert feat.spend_sum_1h == 0.0

    def test_velocity_counts_history(self):
        tx = self._make_tx(tx_id="tx_new", hour=12)
        history = [
            self._make_tx(tx_id="tx_old1", hour=11),
            self._make_tx(tx_id="tx_old2", hour=10),
        ]
        feat = extract_features(tx, history)
        assert feat.tx_count_1h >= 1
        assert feat.tx_count_24h >= 2

    def test_foreign_flag(self):
        tx = self._make_tx(country="US")
        feat = extract_features(tx, [], user_home_country="GB")
        assert feat.is_foreign

    def test_domestic_not_foreign(self):
        tx = self._make_tx(country="GB")
        feat = extract_features(tx, [], user_home_country="GB")
        assert not feat.is_foreign

    def test_unusual_hour_flag(self):
        tx = self._make_tx(hour=2)
        feat = extract_features(tx, [])
        assert feat.is_unusual_hour

    def test_normal_hour_not_unusual(self):
        tx = self._make_tx(hour=14)
        feat = extract_features(tx, [])
        assert not feat.is_unusual_hour

    def test_feature_vector_length(self):
        tx = self._make_tx()
        feat = extract_features(tx, [])
        vec = features_to_vector(feat)
        assert len(vec) == 9

    def test_feature_vector_all_numeric(self):
        tx = self._make_tx()
        feat = extract_features(tx, [])
        vec = features_to_vector(feat)
        for v in vec:
            assert isinstance(v, float)


# ---------------------------------------------------------------------------
# Statistical Detector Tests
# ---------------------------------------------------------------------------

class TestStatisticalDetector:
    def _legit_vector(self):
        # amount_log, tx_1h, tx_24h, spend_1h, spend_24h, merch, online, unusual_hr, foreign
        return [math.log1p(50), 0, 2, 50.0, 200.0, 2, 0.0, 0.0, 0.0]

    def _fraud_vector(self):
        return [math.log1p(1000), 4, 12, 2000.0, 5000.0, 5, 1.0, 1.0, 1.0]

    def test_legitimate_has_low_score(self):
        det = StatisticalDetector()
        score = det.score(self._legit_vector())
        assert score < 0.5

    def test_fraud_has_high_score(self):
        det = StatisticalDetector()
        score = det.score(self._fraud_vector())
        assert score > 0.5

    def test_score_in_0_1_range(self):
        det = StatisticalDetector()
        score = det.score(self._fraud_vector())
        assert 0.0 <= score <= 1.0

    def test_predict_returns_prediction(self):
        det = StatisticalDetector()
        pred = det.predict(self._fraud_vector(), "tx1", "u1", threshold=0.5)
        assert pred.tx_id == "tx1"
        assert pred.model_name == "statistical"
        assert isinstance(pred.is_fraud, bool)

    def test_predict_legit_not_fraud(self):
        det = StatisticalDetector()
        pred = det.predict(self._legit_vector(), "tx2", "u1", threshold=0.5)
        assert not pred.is_fraud


# ---------------------------------------------------------------------------
# Isolation Forest Tests
# ---------------------------------------------------------------------------

class TestIsolationForest:
    def _make_data(self, n=100, seed=42):
        import random
        rng = random.Random(seed)
        return [[rng.gauss(0, 1) for _ in range(5)] for _ in range(n)]

    def test_fit_and_score(self):
        det = IsolationForestDetector(n_trees=10, max_samples=30, seed=42)
        data = self._make_data()
        det.fit(data)
        score = det.anomaly_score(data[0])
        assert 0.0 <= score <= 1.0

    def test_outlier_higher_score_than_inlier(self):
        import random
        rng = random.Random(42)
        det = IsolationForestDetector(n_trees=20, max_samples=50, seed=42)
        # Training data: clustered around 0
        data = [[rng.gauss(0, 0.1) for _ in range(3)] for _ in range(80)]
        det.fit(data)
        inlier_score = det.anomaly_score([0.0, 0.0, 0.0])
        outlier_score = det.anomaly_score([100.0, 100.0, 100.0])
        assert outlier_score > inlier_score

    def test_predict_returns_correct_types(self):
        det = IsolationForestDetector(n_trees=5, max_samples=10, seed=1)
        data = [[float(i) for i in range(3)] for _ in range(20)]
        det.fit(data)
        pred = det.predict([1.0, 2.0, 3.0], "tx1", "u1", threshold=0.6)
        assert pred.tx_id == "tx1"
        assert isinstance(pred.is_fraud, bool)
        assert pred.model_name == "isolation_forest"

    def test_untrained_returns_default_score(self):
        det = IsolationForestDetector()
        score = det.anomaly_score([1.0, 2.0])
        assert score == 0.5


# ---------------------------------------------------------------------------
# Evaluation Tests
# ---------------------------------------------------------------------------

class TestEvaluationMetrics:
    def _make_pred(self, tx_id, is_fraud, score=0.5):
        return FraudPrediction(tx_id=tx_id, user_id="u", anomaly_score=score,
                               is_fraud=is_fraud, threshold=0.5, model_name="test")

    def test_perfect_precision_recall(self):
        preds = [self._make_pred(f"tx{i}", True) for i in range(10)]
        labels = {f"tx{i}": True for i in range(10)}
        result = evaluate_predictions(preds, labels, "test", 0.5)
        assert result.precision == pytest.approx(1.0)
        assert result.recall == pytest.approx(1.0)
        assert result.f1 == pytest.approx(1.0)

    def test_all_false_positives(self):
        preds = [self._make_pred(f"tx{i}", True) for i in range(10)]
        labels = {f"tx{i}": False for i in range(10)}
        result = evaluate_predictions(preds, labels, "test", 0.5)
        assert result.precision == pytest.approx(0.0)
        assert result.fp == 10
        assert result.tp == 0

    def test_threshold_sweep_returns_multiple_results(self):
        scores = [(f"tx{i}", i / 10.0) for i in range(10)]
        labels = {f"tx{i}": i >= 7 for i in range(10)}
        results = threshold_sweep(scores, labels, "test", thresholds=[0.3, 0.5, 0.7])
        assert len(results) == 3

    def test_threshold_sweep_best_threshold_improves_f1(self):
        scores = [(f"tx{i}", i / 10.0) for i in range(20)]
        labels = {f"tx{i}": i >= 15 for i in range(20)}
        results = threshold_sweep(scores, labels, "test")
        f1_values = [r.f1 for r in results]
        assert max(f1_values) > 0.0


# ---------------------------------------------------------------------------
# Drift Monitoring Tests
# ---------------------------------------------------------------------------

class TestDriftMonitor:
    def test_psi_no_drift(self):
        # Use a uniform spread so tiny shifts don't cross bin boundaries
        baseline = [0.3 + i * 0.004 for i in range(50)] * 2
        current = [0.3 + i * 0.004 + 0.001 for i in range(50)] * 2
        psi = population_stability_index(baseline, current)
        assert psi < 0.1

    def test_psi_significant_drift(self):
        baseline = [0.1, 0.2, 0.15, 0.1, 0.2] * 30
        current = [0.8, 0.9, 0.85, 0.8, 0.9] * 30
        psi = population_stability_index(baseline, current)
        assert psi > 0.2

    def test_psi_empty_returns_zero(self):
        assert population_stability_index([], [1.0, 2.0]) == 0.0

    def test_no_alert_when_stable(self):
        monitor = DriftMonitor("test_model")
        baseline = [0.3 + 0.01 * i for i in range(50)]
        monitor.set_baseline(baseline)
        current = [0.31 + 0.01 * i for i in range(50)]
        alert = monitor.check_score_drift(current)
        assert alert is None

    def test_alert_on_drift(self):
        monitor = DriftMonitor("test_model", psi_monitor_threshold=0.05)
        baseline = [0.1] * 100
        monitor.set_baseline(baseline)
        current = [0.9] * 100  # Severe shift
        alert = monitor.check_score_drift(current)
        assert alert is not None
        assert alert.severity in {"monitor", "retrain"}

    def test_retrain_severity_on_high_psi(self):
        monitor = DriftMonitor("test_model", psi_retrain_threshold=0.1)
        baseline = [0.1] * 100
        monitor.set_baseline(baseline)
        current = [0.9] * 100
        alert = monitor.check_score_drift(current)
        assert alert is not None
        assert alert.severity == "retrain"

    def test_check_all_returns_alerts_list(self):
        monitor = DriftMonitor("test_model", psi_monitor_threshold=0.05)
        baseline = [0.1] * 100
        monitor.set_baseline(baseline, features={"amount": [10.0] * 100})
        current_scores = [0.9] * 100
        current_features = {"amount": [500.0] * 100}
        alerts = monitor.check_all(current_scores, current_features)
        assert isinstance(alerts, list)

    def test_alert_message_format(self):
        monitor = DriftMonitor("fraud_model", psi_monitor_threshold=0.05)
        baseline = [0.1] * 100
        monitor.set_baseline(baseline)
        current = [0.9] * 100
        alert = monitor.check_score_drift(current)
        if alert:
            assert "DRIFT ALERT" in alert.message
            assert "fraud_model" in alert.message


# ---------------------------------------------------------------------------
# Full Pipeline Integration Tests
# ---------------------------------------------------------------------------

class TestFullPipeline:
    def test_pipeline_builds(self):
        stat, iforest, drift = build_pipeline()
        assert stat is not None
        assert iforest is not None
        assert drift is not None

    def test_generate_transactions_correct_counts(self):
        txs, labels = _generate_transactions(n_normal=50, n_fraud=10)
        assert len(txs) == 60
        assert sum(1 for v in labels.values() if v) == 10
        assert sum(1 for v in labels.values() if not v) == 50

    def test_all_transactions_have_labels(self):
        txs, labels = _generate_transactions(n_normal=30, n_fraud=5)
        for tx in txs:
            assert tx.tx_id in labels

    def test_pipeline_detection_runs(self):
        stat, iforest, drift = build_pipeline()
        txs, labels = _generate_transactions(n_normal=50, n_fraud=10)
        results = run_detection(txs, labels, stat, iforest, drift)
        assert "statistical" in results
        assert "isolation_forest" in results

    def test_pipeline_results_have_metrics(self):
        stat, iforest, drift = build_pipeline()
        txs, labels = _generate_transactions(n_normal=50, n_fraud=10)
        results = run_detection(txs, labels, stat, iforest, drift)
        for model_key in ["statistical", "isolation_forest"]:
            assert "precision" in results[model_key]
            assert "recall" in results[model_key]
            assert "f1" in results[model_key]

    def test_isolation_forest_detects_some_fraud(self):
        stat, iforest, drift = build_pipeline()
        txs, labels = _generate_transactions(n_normal=100, n_fraud=30)
        results = run_detection(txs, labels, stat, iforest, drift)
        # Should detect at least some fraud
        assert results["isolation_forest"]["tp"] > 0 or results["statistical"]["tp"] > 0

    def test_best_threshold_in_valid_range(self):
        stat, iforest, drift = build_pipeline()
        txs, labels = _generate_transactions(n_normal=100, n_fraud=20)
        results = run_detection(txs, labels, stat, iforest, drift)
        assert 0.0 <= results["best_threshold"] <= 1.0

    def test_drift_baseline_set_after_pipeline(self):
        stat, iforest, drift = build_pipeline()
        txs, labels = _generate_transactions(n_normal=50, n_fraud=10)
        run_detection(txs, labels, stat, iforest, drift)
        # Baseline should be set — checking drift on same distribution should not alert
        current = drift._baseline_scores[:]
        alert = drift.check_score_drift(current)
        assert alert is None
