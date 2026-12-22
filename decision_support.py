"""
Decision-support functions for CWE-120 alert prioritization.

"""

from __future__ import annotations

from typing import Callable, Iterable

import numpy as np
from sklearn.metrics import precision_recall_curve


def select_f1_threshold(validation_labels, validation_scores) -> float:
    """Select the score threshold that maximizes F1 on validation data."""
    labels = np.asarray(validation_labels, dtype=int)
    scores = np.asarray(validation_scores, dtype=float)
    precision, recall, thresholds = precision_recall_curve(labels, scores)

    if thresholds.size == 0:
        return float("inf")

    f1 = 2 * precision[:-1] * recall[:-1] / np.maximum(
        precision[:-1] + recall[:-1], 1e-12
    )
    return float(thresholds[int(np.argmax(f1))])


def select_cost_threshold(
    validation_labels,
    validation_scores,
    false_negative_cost: float,
    false_positive_cost: float = 1.0,
) -> float:
    """
    Select a threshold minimizing validation-set classification cost.

    Cost = FP * false_positive_cost + FN * false_negative_cost.
    """
    labels = np.asarray(validation_labels, dtype=bool)
    scores = np.asarray(validation_scores, dtype=float)

    if labels.ndim != 1 or scores.ndim != 1 or labels.size != scores.size:
        raise ValueError("Labels and scores must be one-dimensional and aligned.")
    if false_negative_cost < 0 or false_positive_cost < 0:
        raise ValueError("Error costs must be non-negative.")
    if labels.size == 0:
        raise ValueError("Validation data must not be empty.")

    order = np.argsort(-scores, kind="stable")
    sorted_scores = scores[order]
    sorted_labels = labels[order]

    true_positives = np.cumsum(sorted_labels)
    false_positives = np.cumsum(~sorted_labels)
    last_in_tie = np.r_[sorted_scores[1:] != sorted_scores[:-1], True]

    fn = int(labels.sum()) - true_positives[last_in_tie]
    fp = false_positives[last_in_tie]
    costs = false_positive_cost * fp + false_negative_cost * fn

    best = int(np.argmin(costs))
    no_alert_cost = false_negative_cost * int(labels.sum())
    if no_alert_cost <= costs[best]:
        return float("inf")
    return float(sorted_scores[last_in_tie][best])


def apply_threshold(scores, threshold: float) -> np.ndarray:
    """Convert continuous risk scores into binary alert decisions."""
    return np.asarray(scores, dtype=float) >= threshold


def rank_for_review(scores) -> np.ndarray:
    """Return row indices ordered from highest to lowest risk score."""
    return np.argsort(-np.asarray(scores, dtype=float), kind="stable")


def select_review_candidates(scores, review_fraction: float) -> np.ndarray:
    """Return the indices of the highest-risk functions within a review budget."""
    if not 0 <= review_fraction <= 1:
        raise ValueError("review_fraction must be between 0 and 1.")
    scores = np.asarray(scores, dtype=float)
    count = int(round(review_fraction * scores.size))
    return rank_for_review(scores)[:count]


def calculate_cost(labels, alerts, false_negative_cost: float,
                   false_positive_cost: float = 1.0) -> float:
    """Calculate total decision cost for a binary alert vector."""
    labels = np.asarray(labels, dtype=bool)
    alerts = np.asarray(alerts, dtype=bool)
    if labels.shape != alerts.shape:
        raise ValueError("Labels and alerts must have the same shape.")
    fp = np.sum(alerts & ~labels)
    fn = np.sum(~alerts & labels)
    return float(false_positive_cost * fp + false_negative_cost * fn)


def build_api_presence_rules(call_counts, risky_call_indices, copy_call_indices):
    """
    Build API-presence rules from a function-by-API count matrix.

    Returns:
      any_api: at least one monitored risky API is present.
      copy_api: at least one selected copy-related API is present.
    """
    counts = np.asarray(call_counts)
    if counts.ndim != 2:
        raise ValueError("call_counts must be a two-dimensional matrix.")
    risky = counts[:, list(risky_call_indices)] > 0
    copy = counts[:, list(copy_call_indices)] > 0
    return {
        "api_any": risky.any(axis=1),
        "api_copy": copy.any(axis=1),
    }


def review_budget_metrics(labels, scores, budgets: Iterable[float]):
    """Compute reviewed count, precision, and recall for each review fraction."""
    labels = np.asarray(labels, dtype=bool)
    scores = np.asarray(scores, dtype=float)
    if labels.shape != scores.shape:
        raise ValueError("Labels and scores must have the same shape.")

    positives = int(labels.sum())
    if positives == 0:
        raise ValueError("At least one positive label is required.")

    order = rank_for_review(scores)
    results = []
    for fraction in budgets:
        if not 0 <= fraction <= 1:
            raise ValueError("Each review budget must be between 0 and 1.")
        count = int(round(float(fraction) * labels.size))
        selected = order[:count]
        found = int(labels[selected].sum())
        results.append({
            "budget": float(fraction),
            "reviewed": count,
            "found": found,
            "recall": found / positives,
            "precision": found / count if count else 0.0,
        })
    return results


def bootstrap_interval(statistic: Callable[[np.ndarray], float],
                       sample_size: int, repetitions: int = 1000,
                       confidence: float = 0.95, random_state: int = 42):
    """
    Percentile bootstrap interval for a statistic over aligned observations.

    The callback receives an array of resampled row indices.
    """
    if sample_size <= 0 or repetitions <= 0:
        raise ValueError("sample_size and repetitions must be positive.")
    if not 0 < confidence < 1:
        raise ValueError("confidence must be between 0 and 1.")

    rng = np.random.default_rng(random_state)
    estimates = np.empty(repetitions, dtype=float)
    for i in range(repetitions):
        indices = rng.integers(0, sample_size, size=sample_size)
        estimates[i] = statistic(indices)

    alpha = (1.0 - confidence) / 2.0
    lower, upper = np.quantile(estimates, [alpha, 1.0 - alpha])
    return float(lower), float(upper), estimates
