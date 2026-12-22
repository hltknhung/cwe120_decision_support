"""
Supplementary model helpers for the CWE-120 study.

The functions expose model fitting and score generation without embedding
dataset paths, fixed paper outputs, checkpointing, or experiment loops.
"""

from __future__ import annotations

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression


def fit_structural_logistic_regression(
    training_features,
    training_labels,
    regularization: float = 0.1,
    class_weight=None,
    max_iter: int = 300,
):
    """Fit logistic regression on a supplied structural-feature matrix."""
    model = LogisticRegression(
        C=regularization,
        class_weight=class_weight,
        solver="lbfgs",
        max_iter=max_iter,
    )
    return model.fit(training_features, training_labels)


def fit_hist_gradient_boosting(
    training_features,
    training_labels,
    random_state: int = 42,
    **model_parameters,
):
    """Fit a histogram-based gradient boosting classifier."""
    model = HistGradientBoostingClassifier(
        random_state=random_state,
        **model_parameters,
    )
    return model.fit(training_features, training_labels)


def fit_lightgbm_classifier(
    training_features,
    training_labels,
    validation_features,
    validation_labels,
    random_state: int = 42,
    n_estimators: int = 1000,
    learning_rate: float = 0.1,
    num_leaves: int = 63,
    min_child_samples: int = 50,
    colsample_bytree: float = 0.5,
    max_bin: int = 63,
    early_stopping_rounds: int = 50,
    **model_parameters,
):
    """
    Fit LightGBM with validation-based early stopping.

    LightGBM is an optional dependency and is imported only when this function
    is called.
    """
    try:
        import lightgbm as lgb
    except ImportError as exc:
        raise ImportError(
            "Install the optional dependency with `pip install lightgbm`."
        ) from exc

    model = lgb.LGBMClassifier(
        n_estimators=n_estimators,
        learning_rate=learning_rate,
        num_leaves=num_leaves,
        min_child_samples=min_child_samples,
        colsample_bytree=colsample_bytree,
        max_bin=max_bin,
        random_state=random_state,
        n_jobs=-1,
        verbose=-1,
        **model_parameters,
    )
    model.fit(
        training_features,
        training_labels,
        eval_set=[(validation_features, validation_labels)],
        eval_metric="average_precision",
        callbacks=[lgb.early_stopping(early_stopping_rounds, verbose=False)],
    )
    return model


def positive_class_scores(model, features):
    """Return positive-class probabilities or decision scores."""
    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(features)
        classes = np.asarray(model.classes_)
        positive_columns = np.flatnonzero(classes == 1)
        if positive_columns.size != 1:
            raise ValueError("The fitted model does not expose class label 1.")
        return probabilities[:, int(positive_columns[0])]
    if hasattr(model, "decision_function"):
        return np.asarray(model.decision_function(features), dtype=float)
    raise TypeError("Model must implement predict_proba or decision_function.")
