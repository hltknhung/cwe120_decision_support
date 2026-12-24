"""Decision layer: cost-sensitive alert selection and capacity-constrained prioritization."""
import numpy as np

from .evaluation import interval, two_sided_p


def cost_threshold(scores, labels, ratio):
    """Threshold minimizing FP + ratio * FN on the given (validation) data; inf means 'issue no alerts'."""
    labels = np.asarray(labels).astype(bool)
    order = np.argsort(-scores, kind="stable")
    s, y = scores[order], labels[order]
    tp, fp = np.cumsum(y), np.cumsum(~y)
    last = np.r_[s[1:] != s[:-1], True]
    cost = fp[last] + ratio * (y.sum() - tp[last])
    k = int(np.argmin(cost))
    return np.inf if ratio * y.sum() <= cost[k] else s[last][k]


def cost_per_function(labels, alerts, ratio):
    labels = labels.astype(bool)
    return (alerts & ~labels).astype(np.float64) + ratio * (~alerts & labels).astype(np.float64)


def normalized_cost(labels, alerts, ratio):
    """Cost divided by the cost of the cheaper trivial policy (no alerts or flag all)."""
    positives = int(np.sum(labels))
    return cost_per_function(labels, alerts, ratio).sum() / min(ratio * positives, len(labels) - positives)


def cost_mode(models, rules, y_validation, y_test, ratios, bootstrap):
    """For each cost ratio: thresholds and model selection within each family on validation cost,
    then one evaluation of the selected models and the fixed rules on the test set.

    models: {family: {name: Scores}}; rules: {name: test alerts}."""
    rows, differences = [], []
    for ratio in ratios:
        alerts, validation_cost = {}, {}
        for family, members in models.items():
            for name, s in members.items():
                threshold = cost_threshold(s.validation, y_validation, ratio)
                validation_cost[name] = normalized_cost(y_validation, s.validation >= threshold, ratio)
                alerts[name] = s.test >= threshold
        selected = {family: min(members, key=validation_cost.get) for family, members in models.items()}
        alerts.update(rules)
        for name, a in alerts.items():
            rows.append(dict(ratio=ratio, policy=name, selected=name in selected.values(),
                             validation_cost=validation_cost.get(name, np.nan),
                             test_cost=normalized_cost(y_test, a, ratio), alerts_per_1000=1000 * a.mean(),
                             recall=float(np.sum(a & y_test.astype(bool)) / y_test.sum())))
        # paired differences: each selected model against each rule, and the selected models against each other
        chosen = list(selected.values())
        pairs = [(m, r) for m in chosen for r in rules] + \
                [(chosen[i], chosen[j]) for i in range(len(chosen)) for j in range(i + 1, len(chosen))]
        for a, b in pairs:
            d = cost_per_function(y_test, alerts[a], ratio) - cost_per_function(y_test, alerts[b], ratio)
            dist = bootstrap.distribution(lambda s: d[s].mean() * 1000)
            low, high = interval(dist)
            differences.append(dict(ratio=ratio, comparison=f"{a} - {b}", difference_per_1000=d.mean() * 1000,
                                    ci_low=low, ci_high=high, p=two_sided_p(dist)))
    return rows, differences


def review_budget(models, ranking_scores, y_validation, y_test, budgets):
    """Recall and precision when the top share of functions is reviewed. Within each family, the model with
    the highest validation recall at a budget is selected. ranking_scores: {name: test scores} (no selection)."""
    def recall_at(scores, labels, budget):
        k = int(round(budget * len(labels)))
        found = int(np.sum(labels[np.argsort(-scores, kind="stable")[:k]]))
        return found / labels.sum(), found / k, found

    rows = []
    for budget in budgets:
        for family, members in models.items():
            validation_recall = {name: recall_at(s.validation, y_validation, budget)[0] for name, s in members.items()}
            best = max(validation_recall, key=validation_recall.get)
            for name, s in members.items():
                recall, precision, found = recall_at(s.test, y_test, budget)
                rows.append(dict(budget=budget, policy=name, selected=name == best, recall=recall,
                                 precision=precision, labeled_found=found))
        for name, scores in ranking_scores.items():
            recall, precision, found = recall_at(scores, y_test, budget)
            rows.append(dict(budget=budget, policy=name, selected=True, recall=recall, precision=precision,
                             labeled_found=found))
    return rows
