"""
Fraud Detection Models
Isolation Forest anomaly detection and statistical threshold-based detection.
Includes model evaluation with precision, recall, F1 at configurable thresholds.
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple


# ---------------------------------------------------------------------------
# Anomaly Score and Prediction
# ---------------------------------------------------------------------------

@dataclass
class FraudPrediction:
    tx_id: str
    user_id: str
    anomaly_score: float  # [0, 1] — higher = more anomalous
    is_fraud: bool
    threshold: float
    model_name: str


# ---------------------------------------------------------------------------
# Statistical Threshold Detector
# ---------------------------------------------------------------------------

class StatisticalDetector:
    """
    Rule-based anomaly detector using statistical thresholds.
    Scores based on multiple heuristic signals.
    """

    def __init__(self, name: str = "statistical"):
        self.name = name

    def score(self, feature_vector: List[float]) -> float:
        """
        Compute anomaly score from feature vector.
        Feature vector: [amount_log, tx_count_1h, tx_count_24h, spend_sum_1h,
                         spend_sum_24h, unique_merchants_24h, is_online,
                         is_unusual_hour, is_foreign]
        """
        amount_log, tx_1h, tx_24h, spend_1h, spend_24h, merch, online, unusual_hr, foreign = feature_vector[:9]

        score = 0.0
        # High amount
        if amount_log > math.log1p(500):
            score += 0.25
        # High velocity
        if tx_1h >= 3:
            score += 0.20
        if tx_24h >= 10:
            score += 0.10
        # High spend
        if spend_1h > 1000:
            score += 0.15
        # Foreign transaction
        if foreign:
            score += 0.15
        # Online transaction at unusual hour
        if online and unusual_hr:
            score += 0.15
        return min(score, 1.0)

    def predict(self, feature_vector: List[float], tx_id: str, user_id: str, threshold: float = 0.5) -> FraudPrediction:
        score = self.score(feature_vector)
        return FraudPrediction(
            tx_id=tx_id,
            user_id=user_id,
            anomaly_score=round(score, 4),
            is_fraud=score >= threshold,
            threshold=threshold,
            model_name=self.name,
        )


# ---------------------------------------------------------------------------
# Isolation Forest (pure Python, simplified)
# ---------------------------------------------------------------------------

class IsolationTree:
    """A single isolation tree for anomaly detection."""

    def __init__(self, max_depth: int, rng: random.Random):
        self.max_depth = max_depth
        self.rng = rng
        self.split_feature: Optional[int] = None
        self.split_value: Optional[float] = None
        self.left: Optional["IsolationTree"] = None
        self.right: Optional["IsolationTree"] = None
        self.size: int = 0
        self.depth: int = 0

    def fit(self, data: List[List[float]], depth: int = 0) -> None:
        self.size = len(data)
        self.depth = depth
        if len(data) <= 1 or depth >= self.max_depth:
            return
        n_features = len(data[0])
        self.split_feature = self.rng.randint(0, n_features - 1)
        col = [row[self.split_feature] for row in data]
        min_val, max_val = min(col), max(col)
        if min_val == max_val:
            return
        self.split_value = self.rng.uniform(min_val, max_val)
        left_data = [row for row in data if row[self.split_feature] < self.split_value]
        right_data = [row for row in data if row[self.split_feature] >= self.split_value]
        if not left_data or not right_data:
            self.split_feature = None
            return
        self.left = IsolationTree(self.max_depth, self.rng)
        self.right = IsolationTree(self.max_depth, self.rng)
        self.left.fit(left_data, depth + 1)
        self.right.fit(right_data, depth + 1)

    def path_length(self, sample: List[float], depth: int = 0) -> float:
        if self.split_feature is None or self.left is None or self.right is None:
            return depth + _c(self.size)
        if sample[self.split_feature] < self.split_value:
            return self.left.path_length(sample, depth + 1)
        return self.right.path_length(sample, depth + 1)


def _c(n: int) -> float:
    """Average path length normalisation constant."""
    if n <= 1:
        return 0.0
    h = math.log(n - 1) + 0.5772156649  # Euler-Mascheroni constant
    return 2 * h - (2 * (n - 1) / n)


class IsolationForestDetector:
    """
    Simplified Isolation Forest for fraud anomaly detection.
    No external dependencies — pure Python.
    """

    def __init__(
        self,
        n_trees: int = 50,
        max_samples: int = 64,
        max_depth: int = 8,
        seed: int = 42,
        name: str = "isolation_forest",
    ):
        self.n_trees = n_trees
        self.max_samples = max_samples
        self.max_depth = max_depth
        self.seed = seed
        self.name = name
        self._trees: List[IsolationTree] = []
        self._trained = False

    def fit(self, data: List[List[float]]) -> None:
        rng = random.Random(self.seed)
        self._trees = []
        for _ in range(self.n_trees):
            sample = rng.sample(data, min(self.max_samples, len(data)))
            tree = IsolationTree(self.max_depth, random.Random(rng.randint(0, 2**32)))
            tree.fit(sample)
            self._trees.append(tree)
        self._trained = True
        self._c_n = _c(min(self.max_samples, len(data)))

    def anomaly_score(self, sample: List[float]) -> float:
        """Returns anomaly score in [0, 1]. Higher = more anomalous."""
        if not self._trained or not self._trees:
            return 0.5
        avg_path = sum(t.path_length(sample) for t in self._trees) / len(self._trees)
        if self._c_n == 0:
            return 0.5
        score = 2 ** (-avg_path / self._c_n)
        return round(float(score), 4)

    def predict(self, feature_vector: List[float], tx_id: str, user_id: str, threshold: float = 0.6) -> FraudPrediction:
        score = self.anomaly_score(feature_vector)
        return FraudPrediction(
            tx_id=tx_id,
            user_id=user_id,
            anomaly_score=score,
            is_fraud=score >= threshold,
            threshold=threshold,
            model_name=self.name,
        )


# ---------------------------------------------------------------------------
# Evaluation Metrics
# ---------------------------------------------------------------------------

@dataclass
class EvaluationResult:
    model_name: str
    threshold: float
    tp: int
    fp: int
    tn: int
    fn: int

    @property
    def precision(self) -> float:
        return self.tp / (self.tp + self.fp) if (self.tp + self.fp) > 0 else 0.0

    @property
    def recall(self) -> float:
        return self.tp / (self.tp + self.fn) if (self.tp + self.fn) > 0 else 0.0

    @property
    def f1(self) -> float:
        p, r = self.precision, self.recall
        return 2 * p * r / (p + r) if (p + r) > 0 else 0.0

    @property
    def fpr(self) -> float:
        """False positive rate — customer disruption proxy."""
        return self.fp / (self.fp + self.tn) if (self.fp + self.tn) > 0 else 0.0

    def to_dict(self) -> Dict:
        return {
            "model": self.model_name,
            "threshold": self.threshold,
            "precision": round(self.precision, 4),
            "recall": round(self.recall, 4),
            "f1": round(self.f1, 4),
            "fpr": round(self.fpr, 4),
            "tp": self.tp, "fp": self.fp, "tn": self.tn, "fn": self.fn,
        }


def evaluate_predictions(
    predictions: List[FraudPrediction],
    ground_truth: Dict[str, bool],
    model_name: str,
    threshold: float,
) -> EvaluationResult:
    tp = fp = tn = fn = 0
    for pred in predictions:
        actual = ground_truth.get(pred.tx_id, False)
        if pred.is_fraud and actual:
            tp += 1
        elif pred.is_fraud and not actual:
            fp += 1
        elif not pred.is_fraud and not actual:
            tn += 1
        else:
            fn += 1
    return EvaluationResult(model_name=model_name, threshold=threshold, tp=tp, fp=fp, tn=tn, fn=fn)


def threshold_sweep(
    scores: List[Tuple[str, float]],  # (tx_id, score)
    ground_truth: Dict[str, bool],
    model_name: str,
    thresholds: Optional[List[float]] = None,
) -> List[EvaluationResult]:
    """Evaluate model at multiple thresholds to find optimal operating point."""
    if thresholds is None:
        thresholds = [0.3, 0.4, 0.5, 0.6, 0.7, 0.8]
    results = []
    for threshold in thresholds:
        preds = [
            FraudPrediction(
                tx_id=tx_id, user_id="", anomaly_score=score,
                is_fraud=score >= threshold, threshold=threshold, model_name=model_name
            )
            for tx_id, score in scores
        ]
        results.append(evaluate_predictions(preds, ground_truth, model_name, threshold))
    return results
