from __future__ import annotations

import re
from typing import Callable, Iterable, Mapping, Sequence

import numpy as np
from scipy.stats import binomtest
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    matthews_corrcoef,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.preprocessing import StandardScaler


# ---------------------------------------------------------------------------
# Source-code representation
# ---------------------------------------------------------------------------

_CONTROL_TOKENS = re.compile(
    r"[A-Za-z_]\w*|\d+|==|!=|<=|>=|&&|\|\||->|\+\+|--|[^\s\w]"
)
_COMMENT_PATTERN = re.compile(r"//[^\n]*|/\*.*?\*/", re.S)
_STRING_PATTERN = re.compile(r'"(?:\\.|[^"\\\n])*"')

_CONTROL_KEYWORDS = (
    "if", "else", "for", "while", "switch", "case",
    "&&", "||", "?", "goto",
)

_API_CALLS = (
    "strcpy", "strcat", "sprintf", "gets", "memcpy", "memmove",
    "scanf", "malloc", "free", "strncpy", "alloca",
)


def extract_static_features(source: str) -> np.ndarray:
    """Extract structural and API-related metrics from one source function."""
    lines = source.splitlines()
    non_empty = [line for line in lines if line.strip()]
    tokens = _CONTROL_TOKENS.findall(source)

    comment_count = sum(
        1 for line in non_empty
        if line.strip().startswith(("//", "/*", "*"))
    )

    complexity_proxy = 1 + sum(
        source.count(token) if not token.isalpha()
        else len(re.findall(rf"\b{re.escape(token)}\b", source))
        for token in _CONTROL_KEYWORDS
    )

    depth = 0
    maximum_depth = 0
    for character in source:
        if character == "{":
            depth += 1
            maximum_depth = max(maximum_depth, depth)
        elif character == "}":
            depth = max(depth - 1, 0)

    structural = [
        len(lines),
        len(non_empty),
        comment_count,
        len(tokens),
        complexity_proxy,
        maximum_depth,
        source.count("*"),
        source.count("["),
        len(re.findall(r"\b\w+\s*\(", source)),
        float(np.mean([len(line) for line in non_empty])) if non_empty else 0.0,
    ]

    api_counts = [
        len(re.findall(rf"\b{re.escape(name)}\s*\(", source))
        for name in _API_CALLS
    ]
    return np.asarray(structural + api_counts, dtype=np.float64)


def preprocess_source(source: str) -> str:
    """Remove comments and string literals before token-based representation."""
    without_comments = _COMMENT_PATTERN.sub(" ", source)
    return _STRING_PATTERN.sub(" ", without_comments)


def build_static_representation(
    functions: Sequence[str],
    training_indices: Sequence[int],
) -> tuple[np.ndarray, StandardScaler]:
    """Build scaled static features using statistics from training instances."""
    raw = np.vstack([extract_static_features(item) for item in functions])
    transformed = np.log1p(raw)

    scaler = StandardScaler()
    scaler.fit(transformed[np.asarray(training_indices, dtype=int)])
    scaled = np.clip(scaler.transform(transformed), -5, 5)
    return scaled.astype(np.float32), scaler


def build_token_representation(
    training_functions: Sequence[str],
    functions: Sequence[str],
    *,
    max_features: int = 20_000,
    min_document_frequency: int = 5,
    ngram_range: tuple[int, int] = (1, 3),
) -> tuple[object, TfidfVectorizer]:
    """Fit a token-based representation on training data and transform inputs."""
    vectorizer = TfidfVectorizer(
        preprocessor=preprocess_source,
        token_pattern=_CONTROL_TOKENS.pattern,
        lowercase=False,
        max_features=max_features,
        min_df=min_document_frequency,
        ngram_range=ngram_range,
        sublinear_tf=True,
        dtype=np.float32,
    )
    vectorizer.fit(training_functions)
    return vectorizer.transform(functions), vectorizer


# ---------------------------------------------------------------------------
# Predictive modelling
# ---------------------------------------------------------------------------

def fit_logistic_model(
    features: object,
    labels: Sequence[int],
    *,
    regularization: float = 1.0,
    class_weight: str | None = None,
) -> LogisticRegression:
    """Fit a logistic-regression classifier on a supplied representation."""
    model = LogisticRegression(
        C=regularization,
        class_weight=class_weight,
        solver="lbfgs",
        max_iter=1000,
    )
    return model.fit(features, labels)


def fit_gradient_boosting_model(
    features: np.ndarray,
    labels: Sequence[int],
    *,
    random_state: int = 42,
) -> HistGradientBoostingClassifier:
    """Fit a gradient-boosting classifier on numeric feature inputs."""
    model = HistGradientBoostingClassifier(random_state=random_state)
    return model.fit(features, labels)


def obtain_risk_scores(model: object, features: object) -> np.ndarray:
    """Return continuous positive-class risk scores from a fitted classifier."""
    if hasattr(model, "predict_proba"):
        return np.asarray(model.predict_proba(features)[:, 1])
    if hasattr(model, "decision_function"):
        return np.asarray(model.decision_function(features))
    raise TypeError("The supplied model does not expose a scoring method.")


# ---------------------------------------------------------------------------
# Validation-based decisions
# ---------------------------------------------------------------------------

def select_f1_threshold(
    validation_labels: Sequence[int],
    validation_scores: Sequence[float],
) -> float:
    """Select a classification threshold that maximizes validation F1."""
    precision, recall, thresholds = precision_recall_curve(
        validation_labels, validation_scores
    )
    if len(thresholds) == 0:
        return 0.5

    denominator = precision[:-1] + recall[:-1]
    f1_values = np.divide(
        2 * precision[:-1] * recall[:-1],
        denominator,
        out=np.zeros_like(denominator),
        where=denominator > 0,
    )
    return float(thresholds[int(np.argmax(f1_values))])


def select_cost_sensitive_threshold(
    validation_labels: Sequence[int],
    validation_scores: Sequence[float],
    *,
    false_positive_cost: float,
    false_negative_cost: float,
) -> float:
    """Select a threshold by minimizing validation-set misclassification cost."""
    labels = np.asarray(validation_labels, dtype=bool)
    scores = np.asarray(validation_scores, dtype=float)

    candidates = np.unique(np.concatenate(([0.0], scores, [1.0])))
    best_threshold = float(candidates[0])
    best_cost = float("inf")

    for threshold in candidates:
        alerts = scores >= threshold
        false_positives = np.count_nonzero(alerts & ~labels)
        false_negatives = np.count_nonzero(~alerts & labels)
        cost = (
            false_positive_cost * false_positives
            + false_negative_cost * false_negatives
        )
        if cost < best_cost:
            best_cost = float(cost)
            best_threshold = float(threshold)

    return best_threshold


def apply_alert_threshold(
    risk_scores: Sequence[float],
    threshold: float,
) -> np.ndarray:
    """Convert continuous risk scores into binary alert decisions."""
    return np.asarray(risk_scores) >= threshold


def rank_for_review(risk_scores: Sequence[float]) -> np.ndarray:
    """Return function indices ordered from highest to lowest predicted risk."""
    return np.argsort(-np.asarray(risk_scores), kind="stable")


def select_review_candidates(
    risk_scores: Sequence[float],
    review_fraction: float,
) -> np.ndarray:
    """Select the highest-ranked functions within a review-capacity fraction."""
    if not 0 <= review_fraction <= 1:
        raise ValueError("review_fraction must be between 0 and 1.")
    scores = np.asarray(risk_scores)
    count = int(round(review_fraction * len(scores)))
    return rank_for_review(scores)[:count]


def calculate_decision_cost(
    labels: Sequence[int],
    alerts: Sequence[bool],
    *,
    false_positive_cost: float,
    false_negative_cost: float,
) -> float:
    """Calculate total decision cost for a set of alert decisions."""
    truth = np.asarray(labels, dtype=bool)
    predicted = np.asarray(alerts, dtype=bool)
    fp = np.count_nonzero(predicted & ~truth)
    fn = np.count_nonzero(~predicted & truth)
    return float(false_positive_cost * fp + false_negative_cost * fn)


# ---------------------------------------------------------------------------
# Evaluation and uncertainty
# ---------------------------------------------------------------------------

def evaluate_predictions(
    labels: Sequence[int],
    risk_scores: Sequence[float],
    threshold: float,
) -> Mapping[str, float]:
    """Calculate predictive metrics for a supplied score threshold."""
    truth = np.asarray(labels)
    scores = np.asarray(risk_scores)
    predictions = scores >= threshold

    return {
        "precision": float(precision_score(truth, predictions, zero_division=0)),
        "recall": float(recall_score(truth, predictions, zero_division=0)),
        "f1": float(f1_score(truth, predictions, zero_division=0)),
        "mcc": float(matthews_corrcoef(truth, predictions)),
        "pr_auc": float(average_precision_score(truth, scores)),
        "roc_auc": float(roc_auc_score(truth, scores)),
    }


def bootstrap_metric_interval(
    labels: Sequence[int],
    predictions_or_scores: Sequence[float],
    metric: Callable[[np.ndarray, np.ndarray], float],
    *,
    repetitions: int = 1000,
    random_state: int = 42,
) -> tuple[float, float, float]:
    """Estimate a metric and percentile interval using paired resampling."""
    truth = np.asarray(labels)
    values = np.asarray(predictions_or_scores)
    rng = np.random.default_rng(random_state)
    estimates = []

    for _ in range(repetitions):
        indices = rng.integers(0, len(truth), len(truth))
        estimates.append(metric(truth[indices], values[indices]))

    estimates = np.asarray(estimates, dtype=float)
    return (
        float(np.mean(estimates)),
        float(np.percentile(estimates, 2.5)),
        float(np.percentile(estimates, 97.5)),
    )


def compare_binary_predictions(
    labels: Sequence[int],
    first_predictions: Sequence[bool],
    second_predictions: Sequence[bool],
) -> Mapping[str, float | int]:
    """Compare two paired binary prediction sets using a McNemar-style test."""
    truth = np.asarray(labels, dtype=bool)
    first_correct = np.asarray(first_predictions, dtype=bool) == truth
    second_correct = np.asarray(second_predictions, dtype=bool) == truth

    first_only = int(np.count_nonzero(first_correct & ~second_correct))
    second_only = int(np.count_nonzero(~first_correct & second_correct))
    discordant = first_only + second_only

    p_value = (
        float(binomtest(min(first_only, second_only), discordant, 0.5).pvalue)
        if discordant else 1.0
    )
    return {
        "first_only_correct": first_only,
        "second_only_correct": second_only,
        "p_value": p_value,
    }
