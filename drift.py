"""
Model Drift Monitoring
Detects distribution shift in fraud scores and features over time.
Triggers retraining alerts when model performance degrades.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple


# ---------------------------------------------------------------------------
# Distribution Statistics
# ---------------------------------------------------------------------------

def mean(values: List[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def variance(values: List[float]) -> float:
    if len(values) < 2:
        return 0.0
    m = mean(values)
    return sum((v - m) ** 2 for v in values) / (len(values) - 1)


def population_stability_index(baseline: List[float], current: List[float], bins: int = 10) -> float:
    """
    Population Stability Index (PSI) — measures distribution drift.
    PSI < 0.1: no significant change
    PSI 0.1-0.2: moderate change, monitor
    PSI > 0.2: significant change, retrain
    """
    if not baseline or not current:
        return 0.0

    all_vals = baseline + current
    min_v, max_v = min(all_vals), max(all_vals)
    if min_v == max_v:
        return 0.0

    bin_width = (max_v - min_v) / bins

    def bin_counts(values: List[float]) -> List[float]:
        counts = [0.0] * bins
        for v in values:
            idx = min(int((v - min_v) / bin_width), bins - 1)
            counts[idx] += 1
        # Normalize to proportions
        total = len(values)
        return [max(c / total, 1e-4) for c in counts]  # avoid log(0)

    base_props = bin_counts(baseline)
    curr_props = bin_counts(current)

    psi = sum(
        (c - b) * math.log(c / b)
        for b, c in zip(base_props, curr_props)
    )
    return round(psi, 6)


# ---------------------------------------------------------------------------
# Drift Monitor
# ---------------------------------------------------------------------------

@dataclass
class DriftAlert:
    model_id: str
    metric: str
    psi: float
    baseline_mean: float
    current_mean: float
    severity: str  # "monitor" | "retrain"

    @property
    def message(self) -> str:
        return (
            f"DRIFT ALERT [{self.model_id}] {self.metric}: "
            f"PSI={self.psi:.4f} ({self.severity.upper()}) | "
            f"baseline_mean={self.baseline_mean:.4f} -> current_mean={self.current_mean:.4f}"
        )


class DriftMonitor:
    """
    Monitors fraud score and feature distributions for drift.
    Compares current window against a baseline reference window.
    """

    def __init__(self, model_id: str, psi_monitor_threshold: float = 0.1, psi_retrain_threshold: float = 0.2):
        self.model_id = model_id
        self.psi_monitor = psi_monitor_threshold
        self.psi_retrain = psi_retrain_threshold
        self._baseline_scores: List[float] = []
        self._baseline_features: Dict[str, List[float]] = {}

    def set_baseline(self, scores: List[float], features: Optional[Dict[str, List[float]]] = None) -> None:
        self._baseline_scores = scores.copy()
        self._baseline_features = {k: v.copy() for k, v in (features or {}).items()}

    def check_score_drift(self, current_scores: List[float]) -> Optional[DriftAlert]:
        if not self._baseline_scores or not current_scores:
            return None
        psi = population_stability_index(self._baseline_scores, current_scores)
        if psi < self.psi_monitor:
            return None
        severity = "retrain" if psi >= self.psi_retrain else "monitor"
        return DriftAlert(
            model_id=self.model_id,
            metric="anomaly_score",
            psi=psi,
            baseline_mean=round(mean(self._baseline_scores), 4),
            current_mean=round(mean(current_scores), 4),
            severity=severity,
        )

    def check_feature_drift(self, feature_name: str, current_values: List[float]) -> Optional[DriftAlert]:
        baseline = self._baseline_features.get(feature_name)
        if not baseline or not current_values:
            return None
        psi = population_stability_index(baseline, current_values)
        if psi < self.psi_monitor:
            return None
        severity = "retrain" if psi >= self.psi_retrain else "monitor"
        return DriftAlert(
            model_id=self.model_id,
            metric=f"feature:{feature_name}",
            psi=psi,
            baseline_mean=round(mean(baseline), 4),
            current_mean=round(mean(current_values), 4),
            severity=severity,
        )

    def check_all(self, current_scores: List[float], current_features: Optional[Dict[str, List[float]]] = None) -> List[DriftAlert]:
        alerts = []
        score_alert = self.check_score_drift(current_scores)
        if score_alert:
            alerts.append(score_alert)
        for fname, fvals in (current_features or {}).items():
            feat_alert = self.check_feature_drift(fname, fvals)
            if feat_alert:
                alerts.append(feat_alert)
        return alerts
