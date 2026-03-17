"""
Transaction Feature Engineering
Extracts fraud-relevant features from transaction sequences.
Simulates Monzo fincrime ML feature pipelines.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional


@dataclass
class Transaction:
    tx_id: str
    user_id: str
    amount: float
    merchant_category: str
    country: str
    hour: int   # 0-23
    is_online: bool
    metadata: Dict = field(default_factory=dict)


@dataclass
class TransactionFeatures:
    user_id: str
    tx_id: str
    # Amount features
    amount: float
    amount_log: float
    # Velocity features
    tx_count_1h: int
    tx_count_24h: int
    spend_sum_1h: float
    spend_sum_24h: float
    # Merchant diversity
    unique_merchants_24h: int
    # Behavioural features
    is_online: bool
    is_unusual_hour: bool  # 00:00–05:00
    is_foreign: bool


def extract_features(
    tx: Transaction,
    history: List[Transaction],
    user_home_country: str = "GB",
) -> TransactionFeatures:
    """
    Extract fraud-relevant features for a transaction.
    history: recent transactions for the same user (sorted newest first).
    """
    # Amount features
    amount_log = math.log1p(tx.amount)

    # Velocity: count and spend in 1h and 24h windows
    tx_count_1h = 0
    tx_count_24h = 0
    spend_sum_1h = 0.0
    spend_sum_24h = 0.0
    merchants_24h = set()

    for prev in history:
        if prev.tx_id == tx.tx_id:
            continue
        hour_diff = abs(tx.hour - prev.hour)
        if hour_diff <= 1:
            tx_count_1h += 1
            spend_sum_1h += prev.amount
        if hour_diff <= 24:
            tx_count_24h += 1
            spend_sum_24h += prev.amount
            merchants_24h.add(prev.merchant_category)

    return TransactionFeatures(
        user_id=tx.user_id,
        tx_id=tx.tx_id,
        amount=tx.amount,
        amount_log=round(amount_log, 4),
        tx_count_1h=tx_count_1h,
        tx_count_24h=tx_count_24h,
        spend_sum_1h=round(spend_sum_1h, 2),
        spend_sum_24h=round(spend_sum_24h, 2),
        unique_merchants_24h=len(merchants_24h),
        is_online=tx.is_online,
        is_unusual_hour=tx.hour < 5,
        is_foreign=tx.country != user_home_country,
    )


def features_to_vector(f: TransactionFeatures) -> List[float]:
    """Convert features to a numeric vector for model input."""
    return [
        f.amount_log,
        float(f.tx_count_1h),
        float(f.tx_count_24h),
        f.spend_sum_1h,
        f.spend_sum_24h,
        float(f.unique_merchants_24h),
        float(f.is_online),
        float(f.is_unusual_hour),
        float(f.is_foreign),
    ]
