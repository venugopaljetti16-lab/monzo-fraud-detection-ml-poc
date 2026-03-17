"""
Fraud Detection Pipeline
Wires together feature engineering, detectors, evaluation, and drift monitoring.
Demonstrates end-to-end ML lifecycle for Monzo-style financial crime detection.
"""
from __future__ import annotations

import random
from typing import Dict, List, Tuple

from features import Transaction, extract_features, features_to_vector
from detector import (
    StatisticalDetector, IsolationForestDetector,
    evaluate_predictions, threshold_sweep, FraudPrediction,
)
from drift import DriftMonitor


# ---------------------------------------------------------------------------
# Synthetic Data Generation
# ---------------------------------------------------------------------------

def _generate_transactions(n_normal: int = 200, n_fraud: int = 30, seed: int = 42) -> Tuple[List[Transaction], Dict[str, bool]]:
    """Generate synthetic transactions with known fraud labels."""
    rng = random.Random(seed)
    transactions = []
    labels: Dict[str, bool] = {}

    # Normal transactions
    for i in range(n_normal):
        tx = Transaction(
            tx_id=f"tx_n{i:04d}",
            user_id=f"user_{rng.randint(1, 50):03d}",
            amount=rng.uniform(5, 200),
            merchant_category=rng.choice(["groceries", "transport", "dining", "retail", "entertainment"]),
            country="GB",
            hour=rng.randint(8, 22),
            is_online=rng.random() < 0.3,
        )
        transactions.append(tx)
        labels[tx.tx_id] = False

    # Fraudulent transactions (unusual patterns)
    for i in range(n_fraud):
        tx = Transaction(
            tx_id=f"tx_f{i:04d}",
            user_id=f"user_{rng.randint(1, 50):03d}",
            amount=rng.uniform(300, 2000),  # High amount
            merchant_category=rng.choice(["online", "electronics", "gambling"]),
            country=rng.choice(["US", "NG", "RO", "GB"]),  # Foreign transactions
            hour=rng.randint(0, 5),  # Unusual hours
            is_online=True,
        )
        transactions.append(tx)
        labels[tx.tx_id] = True

    rng.shuffle(transactions)
    return transactions, labels


def build_pipeline() -> Tuple[StatisticalDetector, IsolationForestDetector, DriftMonitor]:
    """Build and return the full fraud detection pipeline."""
    stat_detector = StatisticalDetector(name="statistical")
    if_detector = IsolationForestDetector(n_trees=30, max_samples=50, seed=42, name="isolation_forest")
    drift_monitor = DriftMonitor(model_id="fraud_detector")
    return stat_detector, if_detector, drift_monitor


def run_detection(
    transactions: List[Transaction],
    labels: Dict[str, bool],
    stat_detector: StatisticalDetector,
    if_detector: IsolationForestDetector,
    drift_monitor: DriftMonitor,
    threshold: float = 0.5,
) -> Dict:
    """Run full detection pipeline and return evaluation results."""
    # Extract features
    feature_vectors = []
    for tx in transactions:
        history = [t for t in transactions if t.user_id == tx.user_id and t.tx_id != tx.tx_id]
        feat = extract_features(tx, history)
        feature_vectors.append((tx.tx_id, tx.user_id, features_to_vector(feat), feat))

    # Train isolation forest on all feature vectors
    all_vectors = [fv[2] for fv in feature_vectors]
    if_detector.fit(all_vectors)

    # Score and predict
    stat_preds = []
    if_preds = []
    if_scores = []

    for tx_id, user_id, vec, feat in feature_vectors:
        sp = stat_detector.predict(vec, tx_id, user_id, threshold)
        ip = if_detector.predict(vec, tx_id, user_id, threshold)
        stat_preds.append(sp)
        if_preds.append(ip)
        if_scores.append((tx_id, ip.anomaly_score))

    # Evaluate
    stat_eval = evaluate_predictions(stat_preds, labels, "statistical", threshold)
    if_eval = evaluate_predictions(if_preds, labels, "isolation_forest", threshold)

    # Threshold sweep for isolation forest
    sweep_results = threshold_sweep(
        if_scores, labels, "isolation_forest",
        thresholds=[0.3, 0.4, 0.5, 0.55, 0.6, 0.65, 0.7],
    )
    best_sweep = max(sweep_results, key=lambda r: r.f1)

    # Set drift baseline
    baseline_scores = [s for _, s in if_scores[:100]]
    drift_monitor.set_baseline(
        baseline_scores,
        features={"amount_log": [v[2][0] for v in feature_vectors[:100]]}
    )

    return {
        "statistical": stat_eval.to_dict(),
        "isolation_forest": if_eval.to_dict(),
        "best_threshold": best_sweep.threshold,
        "best_f1": round(best_sweep.f1, 4),
        "best_precision": round(best_sweep.precision, 4),
        "best_recall": round(best_sweep.recall, 4),
    }


if __name__ == "__main__":
    print("Building Monzo fraud detection ML pipeline...")
    stat, iforest, drift = build_pipeline()

    print("\n--- Generating synthetic transaction dataset ---")
    transactions, labels = _generate_transactions(n_normal=200, n_fraud=30)
    fraud_count = sum(1 for v in labels.values() if v)
    print(f"  Total transactions: {len(transactions)} | Fraud: {fraud_count} | Normal: {len(transactions) - fraud_count}")

    print("\n--- Running detection pipeline ---")
    results = run_detection(transactions, labels, stat, iforest, drift)

    print("\n--- Evaluation Results ---")
    print(f"Statistical detector:  P={results['statistical']['precision']:.3f}  R={results['statistical']['recall']:.3f}  F1={results['statistical']['f1']:.3f}")
    print(f"Isolation Forest:      P={results['isolation_forest']['precision']:.3f}  R={results['isolation_forest']['recall']:.3f}  F1={results['isolation_forest']['f1']:.3f}")
    print(f"Best threshold:        {results['best_threshold']} -> F1={results['best_f1']:.3f}  P={results['best_precision']:.3f}  R={results['best_recall']:.3f}")

    print("\n--- Drift Check (simulating distribution shift) ---")
    shifted_scores = [0.7 + 0.2 * random.random() for _ in range(50)]  # Shifted
    alerts = drift.check_all(shifted_scores, {"amount_log": [3.5 + random.uniform(0, 1) for _ in range(50)]})
    if alerts:
        for a in alerts:
            print(f"  {a.message}")
    else:
        print("  No drift detected")
