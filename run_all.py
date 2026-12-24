"""Runs the complete study on Draper VDISC and writes the results to RESULTS_DIR as CSV files.

Usage:  python run_all.py --data-dir data [--results-dir results] [--skip-flawfinder]
"""
import argparse
import os

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from cwe120 import baselines, config, decision, evaluation, features, models
from cwe120.data import Partitions, build_function_table
from cwe120.near_duplicates import near_duplicate_flags


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", default="data", help="folder with the official Draper VDISC HDF5 files")
    parser.add_argument("--csv", default="vdisc_clean.csv", help="function table (created if missing)")
    parser.add_argument("--results-dir", default="results")
    parser.add_argument("--skip-flawfinder", action="store_true", help="omit the Flawfinder baseline")
    parser.add_argument("--skip-robustness", action="store_true", help="omit the robustness analyses")
    args = parser.parse_args()
    out = args.results_dir
    os.makedirs(out, exist_ok=True)
    save = lambda rows, name: pd.DataFrame(rows).round(4).to_csv(os.path.join(out, name), index=False)

    # data and representations ---------------------------------------------------------------------------
    if not os.path.exists(args.csv):
        build_function_table(args.data_dir, args.csv)
    data = Partitions(args.csv)
    y_train, y_val, y_test = (data.labels(p) for p in ("train", "validation", "test"))
    raw = features.raw_metrics(data.source)
    scaled = features.scale_metrics(raw, data.index["train"])
    m1, m1s = features.metric_representations(scaled, data.index)
    m2 = features.ngram_representation(data, seed=config.SEED)
    m3 = features.combined_representation(m2, m1)
    dense = {"M1": {p: scaled[ix] for p, ix in data.index.items()},
             "M1s": {p: scaled[ix][:, :config.N_STRUCTURAL] for p, ix in data.index.items()}}

    # classifiers -------------------------------------------------------------------------------------------
    fitted = {}
    for name, X in (("M1", m1), ("M2", m2), ("M3", m3), ("M1s", m1s)):
        fitted[f"LR {name}"] = models.logistic_regression(X, y_train, y_val)
    for name in ("M1", "M1s"):
        fitted[f"GB {name}"] = models.gradient_boosting(dense[name], y_train, y_val)
    for name, X in (("M1", m1), ("M2", m2), ("M3", m3)):
        fitted[f"LightGBM {name}"] = models.lightgbm(X, y_train, y_val)
    save([dict(configuration=k, **v.settings) for k, v in fitted.items()], "model_settings.csv")

    # predictive performance at the validation-F1 thresholds ----------------------------------------------
    bootstrap = evaluation.PairedBootstrap(len(y_test), config.N_BOOTSTRAP, config.SEED + 1)
    alerts = {k: v.test >= v.settings["threshold"] for k, v in fitted.items()}
    boot, rows = {}, []
    for k, v in fitted.items():
        boot[k] = bootstrap.f1_and_pr_auc(y_test, alerts[k], v.test)
        (f1_lo, f1_hi), (pr_lo, pr_hi) = evaluation.interval(boot[k][0]), evaluation.interval(boot[k][1])
        rows.append(dict(configuration=k, **evaluation.classification_metrics(y_test, alerts[k], v.test),
                         f1_ci_low=f1_lo, f1_ci_high=f1_hi, pr_auc_ci_low=pr_lo, pr_auc_ci_high=pr_hi))
    save(rows, "predictive_performance.csv")

    primary = [("LR M2", "LR M1"), ("LR M3", "LR M1"), ("LR M3", "LR M2")]
    exploratory = [("LR M1", "LR M1s"), ("LightGBM M2", "LightGBM M1"), ("LightGBM M3", "LightGBM M2")]
    rows = []
    for family, pairs in (("primary", primary), ("exploratory", exploratory)):
        for a, b in pairs:
            for j, metric in enumerate(("f1", "pr_auc")):
                d = boot[a][j] - boot[b][j]
                low, high = evaluation.interval(d)
                rows.append(dict(comparison=f"{a} - {b}", family=family, metric=metric, difference=d.mean(),
                                 ci_low=low, ci_high=high, p=evaluation.two_sided_p(d),
                                 mcnemar_p=evaluation.mcnemar_p(y_test, alerts[a], alerts[b]) if metric == "f1" else np.nan,
                                 bonferroni_alpha=config.ALPHA / len(primary) if family == "primary" else np.nan))
    save(rows, "pairwise_comparisons.csv")

    # rule-based baselines --------------------------------------------------------------------------------
    test_raw = raw[data.index["test"]]
    rules = baselines.api_rules(test_raw)
    ranking = {}
    if not args.skip_flawfinder:
        level, count = baselines.flawfinder_findings(data.code("test"))
        rules["FF-120"], ranking["FF-120"] = baselines.ff120(level, count)
    rows = [dict(policy=k, **evaluation.classification_metrics(y_test, v)) for k, v in rules.items()]
    rows += [dict(policy=f"{k} (ranked)", pr_auc=average_precision_score(y_test, v)) for k, v in ranking.items()]
    save(rows, "rule_baselines.csv")
    if "FF-120" in rules:
        missed = ~rules["FF-120"] & y_test.astype(bool)
        save([dict(configuration=k, labeled_not_flagged=int(missed.sum()), recall=float(alerts[k][missed].mean()))
              for k in fitted if k.split()[0] in ("LR", "LightGBM") and "M1s" not in k], "recall_not_flagged_by_ff120.csv")

    # decision analysis -----------------------------------------------------------------------------------
    families = {"LightGBM": {k: fitted[k] for k in ("LightGBM M1", "LightGBM M2", "LightGBM M3")},
                "LR": {k: fitted[k] for k in ("LR M1", "LR M2", "LR M3")}}
    decision_bootstrap = evaluation.PairedBootstrap(len(y_test), config.N_BOOTSTRAP, config.SEED + 9)
    costs, differences = decision.cost_mode(families, rules, y_val, y_test, config.COST_RATIOS, decision_bootstrap)
    save(costs, "cost_mode.csv")
    save(differences, "cost_mode_differences.csv")
    save(decision.review_budget(families, ranking, y_val, y_test, config.REVIEW_BUDGETS), "capacity_mode.csv")

    if args.skip_robustness:
        return
    # robustness ------------------------------------------------------------------------------------------
    near = near_duplicate_flags(data.code("train"), data.code("test"))
    keep = ~near
    rows = [dict(analysis="near-duplicates", share_of_test=float(near.mean()),
                 share_of_labeled=float(near[y_test == 1].mean()))]
    if y_test[keep].sum() > 0:
        rows += [dict(analysis="without near-duplicates", configuration=k,
                      pr_auc=average_precision_score(y_test[keep], fitted[k].test[keep])) for k in ("LR M1", "LR M2", "LR M3")]

    def refit(X, key, max_iter=config.LR_MAX_ITER):
        s = fitted[key].settings
        return models.logistic_regression(X, y_train, y_val, [s["C"]], [s["class_weight"]], max_iter)

    for seed in config.VOCABULARY_SEEDS:
        m2_seed = features.ngram_representation(data, seed=seed)
        for key, X in (("LR M2", m2_seed), ("LR M3", features.combined_representation(m2_seed, m1))):
            rows.append(dict(analysis=f"vocabulary sample {seed}", configuration=key,
                             pr_auc=average_precision_score(y_test, refit(X, key).test)))
        del m2_seed
    converged = refit(m3, "LR M3", config.CONVERGED_MAX_ITER)
    d = bootstrap.distribution(lambda s: average_precision_score(y_test[s], converged.test[s])
                               - average_precision_score(y_test[s], fitted["LR M2"].test[s]))
    low, high = evaluation.interval(d)
    rows.append(dict(analysis="LR M3 without iteration limit", configuration="LR M3",
                     iterations=converged.settings["iterations"],
                     pr_auc=average_precision_score(y_test, converged.test),
                     difference_to_lr_m2=d.mean(), ci_low=low, ci_high=high))
    save(rows, "robustness.csv")


if __name__ == "__main__":
    main()
