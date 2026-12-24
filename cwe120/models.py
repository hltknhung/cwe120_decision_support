"""Classifiers and selection on validation data."""
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_recall_curve

from .config import (LIGHTGBM, LIGHTGBM_EARLY_STOPPING, LR_C_GRID, LR_CLASS_WEIGHTS, LR_MAX_ITER, SEED)


class Scores:
    """Validation and test scores of one fitted configuration."""

    def __init__(self, validation, test, settings):
        self.validation, self.test, self.settings = validation, test, settings


def f1_threshold(scores, labels):
    """Threshold that maximizes F1 on the given (validation) scores."""
    precision, recall, thresholds = precision_recall_curve(labels, scores)
    f1 = 2 * precision[:-1] * recall[:-1] / np.maximum(precision[:-1] + recall[:-1], 1e-12)
    return float(thresholds[np.argmax(f1)])


def logistic_regression(X, y_train, y_validation, c_grid=LR_C_GRID, class_weights=LR_CLASS_WEIGHTS,
                        max_iter=LR_MAX_ITER):
    """L2-regularized LR; C and class weight maximize validation PR-AUC."""
    best = None
    for class_weight in class_weights:
        for c in c_grid:
            model = LogisticRegression(C=c, class_weight=class_weight, solver="lbfgs",
                                       max_iter=max_iter).fit(X["train"], y_train)
            validation = model.decision_function(X["validation"])
            pr_auc = average_precision_score(y_validation, validation)
            if best is None or pr_auc > best[0]:
                best = (pr_auc, model, validation, dict(C=c, class_weight=class_weight,
                                                        iterations=int(np.max(model.n_iter_))))
    _, model, validation, settings = best
    settings["threshold"] = f1_threshold(validation, y_validation)
    return Scores(validation, model.decision_function(X["test"]), settings)


def gradient_boosting(X, y_train, y_validation):
    """Histogram gradient boosting with scikit-learn defaults (dense input)."""
    model = HistGradientBoostingClassifier(random_state=SEED).fit(X["train"], y_train)
    validation = model.predict_proba(X["validation"])[:, 1]
    settings = dict(iterations=int(model.n_iter_), threshold=f1_threshold(validation, y_validation))
    return Scores(validation, model.predict_proba(X["test"])[:, 1], settings)


def lightgbm(X, y_train, y_validation):
    """LightGBM with early stopping on validation average precision."""
    import lightgbm as lgb

    model = lgb.LGBMClassifier(**LIGHTGBM, random_state=SEED, n_jobs=-1, verbose=-1)
    model.fit(X["train"].astype(np.float32), y_train,
              eval_set=[(X["validation"].astype(np.float32), y_validation)], eval_metric="average_precision",
              callbacks=[lgb.early_stopping(LIGHTGBM_EARLY_STOPPING, verbose=False)])
    validation = model.predict_proba(X["validation"])[:, 1]
    settings = dict(rounds=int(model.best_iteration_ or LIGHTGBM["n_estimators"]),
                    threshold=f1_threshold(validation, y_validation))
    return Scores(validation, model.predict_proba(X["test"])[:, 1], settings)
