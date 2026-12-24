"""Test metrics, paired bootstrap intervals and significance tests."""
import numpy as np
from scipy.stats import binomtest
from sklearn.metrics import (average_precision_score, f1_score, matthews_corrcoef, precision_score,
                             recall_score, roc_auc_score)


def classification_metrics(labels, alerts, scores=None):
    result = dict(precision=precision_score(labels, alerts, zero_division=0), recall=recall_score(labels, alerts),
                  f1=f1_score(labels, alerts), mcc=matthews_corrcoef(labels, alerts),
                  alerts_percent=100 * np.mean(alerts))
    if scores is not None:
        result.update(roc_auc=roc_auc_score(labels, scores), pr_auc=average_precision_score(labels, scores))
    return result


def _f1(labels, alerts):
    tp = np.sum(labels & alerts)
    return 2 * tp / max(2 * tp + np.sum(~labels & alerts) + np.sum(labels & ~alerts), 1)


class PairedBootstrap:
    """Test resamples shared by all configurations, so that differences are paired."""

    def __init__(self, n, n_resamples, seed):
        rng = np.random.default_rng(seed)
        self.samples = [rng.integers(0, n, n) for _ in range(n_resamples)]

    def distribution(self, statistic):
        return np.array([statistic(sample) for sample in self.samples])

    def f1_and_pr_auc(self, labels, alerts, scores):
        labels, alerts = labels.astype(bool), alerts.astype(bool)
        f1 = self.distribution(lambda s: _f1(labels[s], alerts[s]))
        pr_auc = self.distribution(lambda s: average_precision_score(labels[s], scores[s]))
        return f1, pr_auc


def interval(values, level=0.95):
    tail = 100 * (1 - level) / 2
    return float(np.percentile(values, tail)), float(np.percentile(values, 100 - tail))


def two_sided_p(differences):
    return float(min(1.0, 2 * min(np.mean(differences <= 0), np.mean(differences >= 0))))


def mcnemar_p(labels, alerts_a, alerts_b):
    correct_a, correct_b = alerts_a == labels, alerts_b == labels
    only_a, only_b = int(np.sum(correct_a & ~correct_b)), int(np.sum(~correct_a & correct_b))
    return binomtest(min(only_a, only_b), only_a + only_b, 0.5).pvalue if only_a + only_b else 1.0
