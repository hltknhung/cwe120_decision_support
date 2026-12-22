"""
Turns results/*.csv (from experiments_cwe120.py) into LaTeX files for Overleaf:
  table_metrics.tex, table_main.tex, table_pairwise.tex, table_extra.tex, table_tokens.tex, results_text.tex
Run in the folder that contains results/:   python make_tables.py
Upload the six .tex files and results/pr_curves.png to the root of the Overleaf project.
"""
import json, os
import numpy as np, pandas as pd
from sklearn.metrics import average_precision_score

R = "results"
REDUCED = os.environ.get("REDUCED") == "1"          # set REDUCED=1 when the experiment used a subsample
PART = "training sample" if REDUCED else "training partition"
TESTW = "test sample" if REDUCED else "test partition"
ALPHA = 0.05 / 3
tm = pd.read_csv(f"{R}/test_metrics.csv").set_index("config")
ci = pd.read_csv(f"{R}/bootstrap_ci.csv")
pw = pd.read_csv(f"{R}/pairwise_tests.csv")
y_test = np.load(f"{R}/test_scores.npz")["y"]
prev, n_test = y_test.mean(), len(y_test)
NAME = {"M1": "static metrics (M1)", "M2": "token N-grams (M2)", "M3": "the combined representation (M3)",
        "M1s": "the 10 structural metrics (M1s)"}

def esc(t):
    for a, b in [("\\", r"\textbackslash{}"), ("{", r"\{"), ("}", r"\}"), ("&", r"\&"), ("%", r"\%"), ("$", r"\$"),
                 ("#", r"\#"), ("_", r"\_"), ("^", r"\^{}"), ("~", r"\~{}")]:
        t = t.replace(a, b)
    return t
tt = lambda t: r"\texttt{" + esc(str(t)) + "}"
sg = lambda x: f"{x:+.3f}".replace("-0.000", "0.000").replace("+0.000", "0.000")
f4 = lambda x: f"{x:.4f}"
f3 = lambda x: f"{x:.3f}"
def pf(p):
    return "$<$0.002" if p < 0.002 else f"{p:.3f}"
def pm(p):
    return "$<$0.001" if p < 0.001 else f"{p:.3f}"
def write(name, text):
    open(name, "w", encoding="utf-8").write(text)

# ---------------------------------------------------------------- Table: descriptive statistics (train partition)
d = pd.read_csv(f"{R}/metrics_descriptives_train.csv", index_col=0)
rows = "\n".join(f"{tt(k)} & {r['mean']:.2f} & {r['std']:.2f} & {r['50%']:.2f} & {r['75%']:.2f} & {r['max']:,.0f} \\\\"
                 if not k.startswith("call_") else
                 f"{tt(k)} & {r['mean']:.4f} & {r['std']:.4f} & {r['50%']:.2f} & {r['75%']:.2f} & {r['max']:,.0f} \\\\"
                 for k, r in d.iterrows())
write("table_metrics.tex", r"""\begin{table}[t]
\centering
\caption{Descriptive statistics of the 21 static software metrics (raw values, """ + PART + r""").}\label{tab:metrics}
\footnotesize
\begin{tabular}{lrrrrr}
\toprule
Metric & Mean & Std.\ dev. & Median & 75\% & Max \\
\midrule
""" + rows + r"""
\bottomrule
\end{tabular}
\end{table}
""")

# ---------------------------------------------------------------- Table: main results
def cell(cfg, metric):
    r = ci[(ci.config == cfg) & (ci.metric == metric)].iloc[0]
    return f"{f4(tm.loc[cfg, metric])} [{f4(r.lo)}, {f4(r.hi)}]"
def mrow(cfg, label):
    t = tm.loc[cfg]
    return (f"{label} & {f4(t.precision)} & {f4(t.recall)} & {cell(cfg, 'f1')} & {f4(t.mcc)} & "
            f"{f4(t.roc_auc)} & {cell(cfg, 'pr_auc')} \\\\")
write("table_main.tex", r"""\begin{table}[t]
\centering
\caption{Test-set performance for CWE-120 detection (positive class). Point estimates at the validation-selected threshold; 95\% percentile bootstrap intervals for F1 and PR-AUC in brackets. The no-skill PR-AUC is """ + f"{prev:.4f}" + r""".}\label{tab:results}
\footnotesize
\resizebox{\linewidth}{!}{%
\begin{tabular}{lcccccc}
\toprule
Configuration & Precision & Recall & F1-score & MCC & ROC-AUC & PR-AUC \\
\midrule
""" + "\n".join([mrow("M1", "M1 (static metrics)"), mrow("M2", "M2 (token N-grams)"), mrow("M3", "M3 (M1 + M2)")]) + r"""
\bottomrule
\end{tabular}}
\end{table}
""")

# ---------------------------------------------------------------- Table: pairwise
def prow(a, b, metric):
    return pw[(pw.comparison == f"{a} vs {b}") & (pw.metric == metric)].iloc[0]
lines = []
for a, b in [("M2", "M1"), ("M3", "M1"), ("M3", "M2"), ("M1", "M1s"), ("M2", "M1s")]:
    if (a, b) == ("M1", "M1s"):
        lines.append(r"\midrule \multicolumn{6}{l}{\textit{Exploratory comparisons with the structural-only metrics (no correction)}} \\")
    for k, lab in (("f1", "F1"), ("pr_auc", "PR-AUC")):
        r = prow(a, b, k)
        star = "$^{*}$" if (r.boot_p < ALPHA and (r.lo > 0 or r.hi < 0) and (a, b) not in (("M1", "M1s"), ("M2", "M1s"))) else ""
        mc = pm(r.mcnemar_p) if k == "f1" else "---"
        first = f"{a} vs.\\ {b}" if k == "f1" else ""
        lines.append(f"{first} & {lab} & {r['diff']:+.4f}{star} & [{r.lo:+.4f}, {r.hi:+.4f}] & {pf(r.boot_p)} & {mc} \\\\")
write("table_pairwise.tex", r"""\begin{table}[t]
\centering
\caption{Paired bootstrap differences (1,000 resamples of the test partition) and exact McNemar tests on the decisions at the fixed thresholds. $^{*}$: bootstrap $p<0.0167$ (Bonferroni, three comparisons) and the 95\% interval excludes zero.}\label{tab:pairwise}
\footnotesize
\resizebox{\linewidth}{!}{%
\begin{tabular}{llcccc}
\toprule
Comparison & Metric & Mean diff. & 95\% CI & Bootstrap $p$ & McNemar $p$ \\
\midrule
""" + "\n".join(lines) + r"""
\bottomrule
\end{tabular}}
\end{table}
""")

# ---------------------------------------------------------------- Table: supplementary
ex = pd.read_csv(f"{R}/extra_models.csv").set_index("config")
sup = []
for cfg, lab in (("M1", "M1 (21 metrics), LR"), ("M1s", "M1s (10 structural), LR")):
    t = tm.loc[cfg]; sup.append(f"{lab} & {f4(t.precision)} & {f4(t.recall)} & {f4(t.f1)} & {f4(t.pr_auc)} \\\\")
for cfg, lab in (("M1-GB", "M1 (21 metrics), GB"), ("M1s-GB", "M1s (10 structural), GB")):
    t = ex.loc[cfg]; sup.append(f"{lab} & {f4(t.precision)} & {f4(t.recall)} & {f4(t.f1)} & {f4(t.pr_auc)} \\\\")
write("table_extra.tex", r"""\begin{table}[t]
\centering
\caption{Supplementary analyses on the test partition: structural-only metrics (M1s) and gradient boosting (GB) on the metric representations.}\label{tab:extra}
\footnotesize
\begin{tabular}{lcccc}
\toprule
Configuration & Precision & Recall & F1-score & PR-AUC \\
\midrule
""" + "\n".join(sup) + r"""
\bottomrule
\end{tabular}
\end{table}
""")

# ---------------------------------------------------------------- Table: influential tokens
tf = pd.read_csv(f"{R}/top_features_M2.csv").head(12)
tok_rows = "\n".join(f"{tt(r.top_positive)} & {r.coef_pos:+.2f} & {tt(r.top_negative)} & {r.coef_neg:+.2f} \\\\" for r in tf.itertuples())
write("table_tokens.tex", r"""\begin{table}[t]
\centering
\caption{N-grams with the largest positive and negative logistic-regression coefficients in M2.}\label{tab:tokens}
\footnotesize
\begin{tabular}{lrlr}
\toprule
Positive N-gram & Coef. & Negative N-gram & Coef. \\
\midrule
""" + tok_rows + r"""
\bottomrule
\end{tabular}
\end{table}
""")

# ---------------------------------------------------------------- Data-driven sentences
VNOTE = {}
def verdict(a, b):
    """Sentence comparing a with b on PR-AUC and F1; returns (sentence, label) label in {'a','b','none'}."""
    parts, sig = [], {}
    for k, lab in (("pr_auc", "PR-AUC"), ("f1", "F1-score")):
        r = prow(a, b, k)
        s = r.boot_p < ALPHA and (r.lo > 0 or r.hi < 0)
        sig[k] = (s, 1 if r["diff"] > 0 else -1)
        parts.append(f"{lab} ($\\Delta={sg(r['diff'])}$, 95\\% CI [{sg(r.lo)}, {sg(r.hi)}], $p$ {('<0.002' if r.boot_p < 0.002 else '= ' + f'{r.boot_p:.3f}')})")
    na, nb = NAME[a], NAME[b]
    sa = [k for k, (s, d_) in sig.items() if s and d_ > 0]
    sb = [k for k, (s, d_) in sig.items() if s and d_ < 0]
    lab = {"pr_auc": "PR-AUC", "f1": "F1-score"}
    if len(sa) == 2:
        txt, who = f"{na[0].upper() + na[1:]} significantly outperformed {nb} on both PR-AUC and F1-score", "a"
    elif len(sb) == 2:
        txt, who = f"{nb[0].upper() + nb[1:]} significantly outperformed {na} on both PR-AUC and F1-score", "b"
    elif sa and not sb:
        txt, who = f"{na[0].upper() + na[1:]} outperformed {nb} significantly on {lab[sa[0]]} only", "a"
    elif sb and not sa:
        txt, who = f"{nb[0].upper() + nb[1:]} outperformed {na} significantly on {lab[sb[0]]} only", "b"
    else:
        txt, who = f"No statistically significant difference between {na} and {nb} was found after Bonferroni correction", "none"
    mc = prow(a, b, "f1").mcnemar_p
    nsig = max(len(sa), len(sb))
    note = (" The McNemar test, which weighs all decisions and is dominated by the negative class, did not reach significance; "
            "the evidence for the difference rests on the positive-class metrics.") if (who != "none" and mc >= ALPHA) else ""
    VNOTE[(a, b)] = (nsig, note)
    return f"{txt} (differences {a} minus {b}: {parts[0]}; {parts[1]}; exact McNemar test on the decisions: $p$ {('$<$ 0.001' if mc < 0.001 else '= ' + f'{mc:.3f}')})", who

v21, w21 = verdict("M2", "M1")
v31, w31 = verdict("M3", "M1")
v32, w32 = verdict("M3", "M2")

n21, note21 = VNOTE[("M2", "M1")]; n32, note32 = VNOTE[("M3", "M2")]
interp1 = {"a": "This is consistent with the fact that aggregated metrics discard the identity and order of the tokens, which the N-gram representation retains."
                if n21 == 2 else "This provides only partial support for the idea that the identity and order of the tokens, which the N-gram representation retains, matter beyond aggregated metrics.",
           "b": "In this setting, therefore, the local lexical information was not more useful than aggregated metrics that already include explicit counts of risky calls.",
           "none": "The local lexical information of the N-grams therefore did not provide a measurable advantage over the metric representation in this setting."}[w21] + note21
interp2 = {"a": "Adding the metrics to the N-grams improved on the N-gram representation alone on both primary metrics, which suggests that the metrics carry complementary information."
                if n32 == 2 else "Adding the metrics to the N-grams improved one of the two primary metrics only, so the evidence that the metrics carry complementary information is partial and should be interpreted with caution.",
           "b": "Adding the metrics to the N-grams degraded the N-gram representation, which may reflect the different scales and distributions of the two feature groups under a single regularization strength.",
           "none": "Adding the metrics to the N-grams did not change the performance of the N-gram representation significantly, which suggests that the aggregated information is largely redundant given the lexical features."}[w32] + note32

def pr_line(c):
    return f"precision {f3(tm.loc[c, 'precision'])} and recall {f3(tm.loc[c, 'recall'])}"
best_p = tm.loc[["M1", "M2", "M3"], "precision"].idxmax(); best_r = tm.loc[["M1", "M2", "M3"], "recall"].idxmax()
rq3 = (f"At the validation-selected thresholds, M1 reached {pr_line('M1')}, M2 reached {pr_line('M2')} and M3 reached {pr_line('M3')}. "
       f"The highest precision was obtained by {best_p} and the highest recall by {best_r}. "
       f"For reference, a random classifier would have a precision equal to the test prevalence ({prev:.4f}).")

main_sum = (f"On the {n_test:,}-function {TESTW} (CWE-120 prevalence {100 * prev:.2f}\\%), PR-AUC was {f4(tm.loc['M1', 'pr_auc'])} for M1, "
            f"{f4(tm.loc['M2', 'pr_auc'])} for M2 and {f4(tm.loc['M3', 'pr_auc'])} for M3, against a no-skill baseline of {prev:.4f}; "
            f"F1-score was {f4(tm.loc['M1', 'f1'])}, {f4(tm.loc['M2', 'f1'])} and {f4(tm.loc['M3', 'f1'])}, respectively.")

v1s, _ = verdict("M1", "M1s"); v2s, _ = verdict("M2", "M1s")
suppl = (f"Restricting M1 to its 10 structural metrics (M1s) gave PR-AUC {f4(tm.loc['M1s', 'pr_auc'])} and F1-score {f4(tm.loc['M1s', 'f1'])}. "
         f"Comparing M1 with M1s isolates the contribution of the 11 risky-call counts: {v1s}. Comparing M2 with M1s: {v2s}. "
         f"These two comparisons are exploratory and are not part of the Bonferroni family. "
         f"With gradient boosting, the PR-AUC of the metric representations was {f4(ex.loc['M1-GB', 'pr_auc'])} (M1) and {f4(ex.loc['M1s-GB', 'pr_auc'])} (M1s), "
         f"compared with {f4(tm.loc['M2', 'pr_auc'])} for the logistic-regression N-gram model (M2).")

# tokens
RISKY = ["strcpy", "strcat", "sprintf", "gets", "memcpy", "memmove", "scanf", "strncpy", "alloca", "malloc", "free"]
t25 = pd.read_csv(f"{R}/top_features_M2.csv")
k_risky = sum(any(r in str(t) for r in RISKY) for t in t25.top_positive)
top5p = ", ".join(tt(t) for t in t25.top_positive.head(5)); top5n = ", ".join(tt(t) for t in t25.top_negative.head(5))
watch = pd.read_csv(f"{R}/watch_tokens_M2.csv") if os.path.exists(f"{R}/watch_tokens_M2.csv") else pd.DataFrame(columns=["token", "coef", "rank_from_top"])
wtxt = "; ".join(f"{tt(r.token)} ({r.coef:+.2f}, rank {int(r.rank_from_top):,})" for r in watch.itertuples()
                 if r.token in ("strcpy", "sprintf", "gets", "memcpy", "strncpy", "sizeof"))
tokens = (f"The five N-grams with the largest positive coefficients were {top5p}, and the five with the most negative coefficients were {top5n}. "
          f"Among the 25 highest-weighted N-grams, {k_risky} contain the name of at least one of the 11 risky functions monitored in M1. "
          + (f"The coefficients of selected unigrams (coefficient, rank among all N-grams from the top) were: {wtxt}." if wtxt else ""))

abstract = (f"On the {TESTW}, the PR-AUC was {f3(tm.loc['M1', 'pr_auc'])} for static metrics, {f3(tm.loc['M2', 'pr_auc'])} for token N-grams and "
            f"{f3(tm.loc['M3', 'pr_auc'])} for their combination (no-skill baseline {prev:.3f}). {v21.split(' (differences')[0]}. {v32.split(' (differences')[0]}.")
concl = (f"{main_sum} {v21.split(' (differences')[0]}. {v32.split(' (differences')[0]}.")


# ================================================================ thresholds and hyper-parameters
import math
sigm = lambda z_: 1 / (1 + math.exp(-z_))
best = json.load(open(f"{R}/results.json"))
ex2 = pd.read_csv(f"{R}/extra_models.csv").set_index("config")
hrows = []
for cfg, lab in (("M1", "M1 (21 metrics)"), ("M2", "M2 (token N-grams)"), ("M3", "M3 (M1 + M2)"), ("M1s", "M1s (10 structural)")):
    b_ = best[cfg]; thr_ = b_["threshold"]
    hrows.append(f"{lab} & LR & {b_['C']:g} & {b_['class_weight'].lower()} & {thr_:+.3f} & {sigm(thr_):.3f} & {f4(b_['val_pr_auc'])} & {f4(b_['val_f1'])} \\\\")
hrows.append(r"\midrule")
for cfg, lab in (("M1-GB", "M1 (21 metrics)"), ("M1s-GB", "M1s (10 structural)")):
    r_ = ex2.loc[cfg]
    hrows.append(f"{lab} & GB & --- & --- & --- & {r_.threshold:.3f} & {f4(r_.val_pr_auc)} & {f4(r_.val_f1)} \\\\")
write("table_hyper.tex", r"""\begin{table}[t]
\centering
\caption{Selected hyper-parameters and decision thresholds, all chosen on the validation data. LR: L2-regularized logistic regression; GB: gradient boosting. For LR the threshold is given on the decision-function (log-odds) scale and as the equivalent predicted probability; for GB the threshold is on the predicted probability.}\label{tab:hyper}
\footnotesize
\resizebox{\linewidth}{!}{%
\begin{tabular}{llcccccc}
\toprule
Representation & Model & $C$ & Class weight & Threshold (score) & Threshold (prob.) & Val.\ PR-AUC & Val.\ F1 \\
\midrule
""" + "\n".join(hrows) + r"""
\bottomrule
\end{tabular}}
\end{table}
""")
gbp = json.load(open(f"{R}/gb_params_M1.json")); gbp2 = json.load(open(f"{R}/gb_params_M1s.json"))
gb_text = (f"The gradient-boosting classifier is scikit-learn's \\texttt{{HistGradientBoostingClassifier}} with its default settings "
           f"(log-loss, learning rate {gbp['learning_rate']:g}, at most {gbp['max_iter']} iterations, at most {gbp['max_leaf_nodes']} leaves per tree, "
           f"no depth limit, at least {gbp['min_samples_leaf']} samples per leaf, L2 penalty {gbp['l2_regularization']:g}, {gbp['max_bins']} histogram bins, "
           f"early stopping on an internal {int(gbp['validation_fraction'] * 100)}\\% validation split with patience {gbp['n_iter_no_change']}, "
           f"random seed {gbp['random_state']}); the fitted models used {gbp['n_iter_fitted']} (M1) and {gbp2['n_iter_fitted']} (M1s) iterations. "
           f"No hyper-parameter search was performed for this robustness check; its decision threshold was chosen on the validation data in the same way as for logistic regression.")

# ================================================================ practical significance (confusion counts, review budgets)
zs = np.load(f"{R}/test_scores.npz"); yv = zs["y"].astype(bool); nT = len(yv)
CF = ("M1", "M2", "M3", "M1s")
PRD = {c: zs[c] >= best[c]["threshold"] for c in CF}
cnt = {c: dict(TP=int((PRD[c] & yv).sum()), FP=int((PRD[c] & ~yv).sum()), FN=int((~PRD[c] & yv).sum()), TN=int((~PRD[c] & ~yv).sum())) for c in CF}
brng2 = np.random.default_rng(7)
PAIRS = [("M2", "M1"), ("M3", "M2"), ("M3", "M1")]
bd = {p: [[], []] for p in PAIRS}
for _ in range(1000):
    bi = brng2.integers(0, nT, nT); yb_ = yv[bi]
    for a_, b_ in PAIRS:
        pa, pb = PRD[a_][bi], PRD[b_][bi]
        bd[(a_, b_)][0].append(int((pa & yb_).sum() - (pb & yb_).sum())); bd[(a_, b_)][1].append(int((pa & ~yb_).sum() - (pb & ~yb_).sum()))
crow = "\n".join(f"{lab} & {cnt[c]['TP']:,} & {cnt[c]['FP']:,} & {cnt[c]['FN']:,} & {cnt[c]['TN']:,} & {cnt[c]['TP'] + cnt[c]['FP']:,} & {(cnt[c]['TP'] + cnt[c]['FP']) / max(cnt[c]['TP'], 1):.2f} \\\\"
                 for c, lab in (("M1", "M1 (21 metrics)"), ("M2", "M2 (token N-grams)"), ("M3", "M3 (M1 + M2)"), ("M1s", "M1s (10 structural)")))
drow, ptxt = [], []
for a_, b_ in PAIRS:
    dtp = cnt[a_]["TP"] - cnt[b_]["TP"]; dfp = cnt[a_]["FP"] - cnt[b_]["FP"]
    ltp, utp = np.percentile(bd[(a_, b_)][0], [2.5, 97.5]); lfp, ufp = np.percentile(bd[(a_, b_)][1], [2.5, 97.5])
    both_neg = dtp < 0 and dfp < 0
    mp = dtp / (dtp + dfp) if (dtp + dfp) != 0 and (dtp * dfp >= 0) else float("nan")
    ratio = (dfp / dtp) if dtp != 0 else float("nan")
    mp_s = "---" if math.isnan(mp) else (f"{mp:.2f} (removed)" if both_neg else f"{mp:.2f}")
    ra_s = "---" if (math.isnan(ratio) or ratio < 0) else (f"{ratio:.1f}$^\\dagger$" if both_neg else f"{ratio:.1f}")
    drow.append(f"{a_} vs.\\ {b_} & {dtp:+,} [{ltp:+,.0f}, {utp:+,.0f}] & {dfp:+,} [{lfp:+,.0f}, {ufp:+,.0f}] & {mp_s} & {ra_s} \\\\")
    prec_b = cnt[b_]["TP"] / max(cnt[b_]["TP"] + cnt[b_]["FP"], 1); prec_a = cnt[a_]["TP"] / max(cnt[a_]["TP"] + cnt[a_]["FP"], 1)
    if dtp > 0 and dfp > 0:
        cmp_ = "below" if mp < prec_b else "above"
        ptxt.append(f"{a_} identified {dtp} more CWE-120-labelled functions than {b_} (95\\% CI [{ltp:.0f}, {utp:.0f}]) but also flagged {dfp} more functions without that label (95\\% CI [{lfp:.0f}, {ufp:.0f}]); "
                    f"the additional alerts therefore had a precision of {100 * mp:.0f}\\%, {cmp_} the {100 * prec_b:.0f}\\% precision of the alerts of {b_}, and the change pays off only if a missed positive is considered more than {ratio:.1f} times as costly as a false alarm")
    elif dtp >= 0 and dfp <= 0:
        ptxt.append(f"{a_} identified {dtp} more labelled functions than {b_} while flagging {-dfp} fewer unlabelled ones, i.e., it dominated {b_} at these thresholds")
    elif both_neg:
        ptxt.append(f"{a_} flagged {-dtp} fewer CWE-120-labelled functions than {b_} (95\\% CI [{-utp:.0f}, {-ltp:.0f}]) and {-dfp} fewer functions without that label (95\\% CI [{-ufp:.0f}, {-lfp:.0f}]); "
                    f"the alerts it removed had a precision of only {100 * mp:.0f}\\%, so {a_} is preferable whenever a missed positive costs less than {ratio:.1f} false alarms, and {b_} otherwise")
    else:
        ptxt.append(f"{a_} changed the number of true positives by {dtp:+d} and of false positives by {dfp:+d} relative to {b_}")
write("table_confusion.tex", r"""\begin{table}[t]
\centering
\caption{Confusion counts on the test data at the validation-selected thresholds (top), and paired differences with 95\% bootstrap intervals (bottom). ``Reviewed per TP'' is the number of flagged functions that must be inspected to find one function carrying the CWE-120 label; the last column is the break-even cost ratio $\Delta$FP/$\Delta$TP (the first representation is preferable only if a missed positive costs more than this many false alarms). $^\dagger$Both differences negative: the first representation raises fewer alerts; the precision shown is that of the removed alerts, and the first representation is preferable only if a missed positive costs \emph{less} than this many false alarms.}\label{tab:confusion}
\footnotesize
\resizebox{\linewidth}{!}{%
\begin{tabular}{lrrrrrr}
\toprule
Configuration & TP & FP & FN & TN & Flagged & Reviewed per TP \\
\midrule
""" + crow + r"""
\bottomrule
\end{tabular}}

\vspace{2mm}
\resizebox{0.9\linewidth}{!}{%
\begin{tabular}{lcccc}
\toprule
Comparison & $\Delta$TP [95\% CI] & $\Delta$FP [95\% CI] & Precision of extra alerts & Break-even cost ratio \\
\midrule
""" + "\n".join(drow) + r"""
\bottomrule
\end{tabular}}
\end{table}
""")
# fixed review budgets
FR = (0.01, 0.02, 0.05)
brow = []
for c, lab in (("M1", "M1 (21 metrics)"), ("M2", "M2 (token N-grams)"), ("M3", "M3 (M1 + M2)")):
    o = np.argsort(-zs[c], kind="stable"); cells = []
    for f_ in FR:
        k = int(round(f_ * nT)); tp_ = int(yv[o[:k]].sum()); cells.append(f"{tp_ / yv.sum():.3f} & {tp_ / k:.3f}")
    brow.append(f"{lab} & " + " & ".join(cells) + r" \\")
write("table_budget.tex", r"""\begin{table}[t]
\centering
\caption{Recall and precision when only the top-scoring 1\%, 2\% or 5\% of the test functions are reviewed (threshold-free view of the practical trade-off).}\label{tab:budget}
\footnotesize
\begin{tabular}{lcccccc}
\toprule
 & \multicolumn{2}{c}{Top 1\%} & \multicolumn{2}{c}{Top 2\%} & \multicolumn{2}{c}{Top 5\%} \\
Configuration & Recall & Precision & Recall & Precision & Recall & Precision \\
\midrule
""" + "\n".join(brow) + r"""
\bottomrule
\end{tabular}
\end{table}
""")
o2, o3 = np.argsort(-zs["M2"], kind="stable"), np.argsort(-zs["M3"], kind="stable"); k2 = int(round(0.02 * nT))
rec = lambda o_, k_: yv[o_[:k_]].sum() / yv.sum()
budget_txt = (f"When only the top 2\\% of the functions ({k2} functions) are reviewed, recall was {rec(np.argsort(-zs['M1'], kind='stable'), k2):.3f} for M1, "
              f"{rec(o2, k2):.3f} for M2 and {rec(o3, k2):.3f} for M3.")
practical = ("; ".join(ptxt[:2]) + ". " + budget_txt + " The number of functions that had to be inspected to find one labelled function was "
             f"{(cnt['M1']['TP'] + cnt['M1']['FP']) / cnt['M1']['TP']:.2f} for M1, {(cnt['M2']['TP'] + cnt['M2']['FP']) / cnt['M2']['TP']:.2f} for M2 and "
             f"{(cnt['M3']['TP'] + cnt['M3']['FP']) / cnt['M3']['TP']:.2f} for M3.")

# ================================================================ near-duplicates between training and evaluation data
dup_text, dedup_text = "", ""
if os.path.exists(f"{R}/near_dup_full.csv") and os.path.exists(f"{R}/near_dup_sample.csv"):
    nf = pd.read_csv(f"{R}/near_dup_full.csv").set_index("partition"); ns = pd.read_csv(f"{R}/near_dup_sample.csv").set_index("partition")
    def drow_(ref, q, r_, n_pos_pct, t2, n90, n80):
        return f"{ref} & {q} & {int(r_.n):,} & {t2:.2f} & {n90:.2f} & {n80:.2f} & {n_pos_pct:.1f} \\\\"
    dl = []
    for q in ("validate", "test"):
        r_ = nf.loc[q]; dl.append(drow_("Full training partition", q.capitalize(), r_, r_.near_pos_pct_of_pos, r_.t2_pct, r_.near90_pct, r_.near_pct))
    if REDUCED:
      dl.append(r"\midrule")
      for q in ("validate", "test"):
        r_ = ns.loc[q]; dl.append(drow_("Training sample used", q.capitalize(), r_, 100 * r_.near_pos / r_.positives, r_.t2_pct, r_.near90_pct, r_.near_pct))
    write("table_dupstats.tex", r"""\begin{table}[t]
\centering
\caption{Percentage of validation/test functions with a near-duplicate in the training data (estimated Jaccard similarity of abstracted 3-token shingles; ``identical'' = same abstracted token sequence). Last column: percentage of CWE-120-labelled functions with a near-duplicate ($\geq 0.8$).}\label{tab:dupstats}
\footnotesize
\resizebox{\linewidth}{!}{%
\begin{tabular}{llrrrrr}
\toprule
Training reference & Query set & Functions & Identical (\%) & Sim.\ $\geq 0.9$ (\%) & Sim.\ $\geq 0.8$ (\%) & Positives, $\geq 0.8$ (\%) \\
\midrule
""" + "\n".join(dl) + r"""
\bottomrule
\end{tabular}}
\end{table}
""")
    t_ = nf.loc["test"]; s_ = ns.loc["test"]
    dup_text = (f"Using the full official partitions, no validation or test function is textually identical to a training function after removing comments and whitespace, "
                f"and {t_.t2_in_train:.0f} test functions ({t_.t2_pct:.2f}\\%) are identical to a training function after abstracting identifiers and literals. "
                f"However, {t_.near_pct:.1f}\\% of the test functions have a near-duplicate in the training partition at a similarity of at least 0.8 ({t_.near90_pct:.1f}\\% at 0.9), "
                f"and {t_.near_pos_pct_of_pos:.1f}\\% of the test functions labelled CWE-120 do; for {t_.pos_best_match_is_pos_pct:.0f}\\% of these labelled functions the closest training function is also labelled CWE-120, "
                f"although only about 3.7\\% of the training functions carry that label. "
                + (f"Because the experiments use a smaller training sample, the exposure in practice was lower: {s_.near_pct:.1f}\\% of the test sample ({int(s_.near_in_train_sample):,} functions, "
                   f"{int(s_.near_pos)} of them labelled CWE-120) have a near-duplicate in the training sample." if REDUCED else ""))
    if os.path.exists(f"{R}/near_dup_flags_test.npz"):
        fl = np.load(f"{R}/near_dup_flags_test.npz")["test"].astype(bool)
        if len(fl) == nT and (~fl).any() and yv[~fl].any() and (~yv[~fl].astype(bool)).any():
            kp = ~fl; yk = yv[kp]
            def met(c):
                p_ = PRD[c][kp]; tp_ = (p_ & yk).sum()
                return dict(p=tp_ / max(p_.sum(), 1), r=tp_ / yk.sum(), f1=2 * tp_ / max(2 * tp_ + (p_ & ~yk).sum() + (~p_ & yk).sum(), 1),
                            ap=average_precision_score(yk, zs[c][kp]))
            mk = {c: met(c) for c in ("M1", "M2", "M3")}
            bdd = np.random.default_rng(11); nk = kp.sum(); bb = {c: {"f1": [], "ap": []} for c in mk}
            ysub = yk; psub = {c: PRD[c][kp] for c in mk}; ssub = {c: zs[c][kp] for c in mk}
            for _ in range(1000):
                bi = bdd.integers(0, nk, nk); yb_ = ysub[bi]
                for c in mk:
                    tp_ = (psub[c][bi] & yb_).sum(); bb[c]["f1"].append(2 * tp_ / max(2 * tp_ + (psub[c][bi] & ~yb_).sum() + (~psub[c][bi] & yb_).sum(), 1))
                    bb[c]["ap"].append(average_precision_score(yb_, ssub[c][bi]))
            drl = []
            for c, lab in (("M1", "M1 (21 metrics)"), ("M2", "M2 (token N-grams)"), ("M3", "M3 (M1 + M2)")):
                a_f = ci[(ci.config == c) & (ci.metric == "f1")].iloc[0]; a_p = ci[(ci.config == c) & (ci.metric == "pr_auc")].iloc[0]
                drl.append(f"{lab} & {tm.loc[c, 'f1']:.4f} & {tm.loc[c, 'pr_auc']:.4f} & {f4(mk[c]['p'])} & {f4(mk[c]['r'])} & "
                           f"{f4(mk[c]['f1'])} [{np.percentile(bb[c]['f1'], 2.5):.4f}, {np.percentile(bb[c]['f1'], 97.5):.4f}] & "
                           f"{f4(mk[c]['ap'])} [{np.percentile(bb[c]['ap'], 2.5):.4f}, {np.percentile(bb[c]['ap'], 97.5):.4f}] \\\\")
            write("table_dedup.tex", r"""\begin{table}[t]
\centering
\caption{Sensitivity to near-duplicates: performance on the complete test """ + ("sample" if REDUCED else "partition") + r""" versus on the test functions that have no near-duplicate (similarity $\geq 0.8$) in the """ + PART + r""" (""" + f"{int(kp.sum()):,}" + r""" functions, """ + f"{int(yk.sum())}" + r""" positives). Same models and thresholds; 95\% bootstrap intervals in brackets.}\label{tab:dedup}
\footnotesize
\resizebox{\linewidth}{!}{%
\begin{tabular}{lcccccc}
\toprule
 & \multicolumn{2}{c}{All test functions} & \multicolumn{4}{c}{Without near-duplicates} \\
Configuration & F1 & PR-AUC & Precision & Recall & F1 & PR-AUC \\
\midrule
""" + "\n".join(drl) + r"""
\bottomrule
\end{tabular}}
\end{table}
""")
            def dd(a_, b_, k_):
                d_ = np.array(bb[a_][k_]) - np.array(bb[b_][k_]); return d_.mean(), np.percentile(d_, 2.5), np.percentile(d_, 97.5)
            order_all = tm.loc[["M1", "M2", "M3"], "pr_auc"].rank().tolist() == pd.Series({c: mk[c]["ap"] for c in ("M1", "M2", "M3")}).rank().tolist()
            d21 = dd("M2", "M1", "ap"); d32 = dd("M3", "M2", "ap"); f21 = dd("M2", "M1", "f1"); f32 = dd("M3", "M2", "f1")
            excl = lambda t_: "excludes zero" if (t_[1] > 0 or t_[2] < 0) else "includes zero"
            dedup_text = (f"After removing the {int(fl.sum()):,} test functions ({100 * fl.mean():.1f}\\%) that have a near-duplicate in the {PART}, the PR-AUC was "
                          f"{mk['M1']['ap']:.3f} for M1, {mk['M2']['ap']:.3f} for M2 and {mk['M3']['ap']:.3f} for M3 (F1-score {mk['M1']['f1']:.3f}, {mk['M2']['f1']:.3f} and {mk['M3']['f1']:.3f}), "
                          f"compared with {tm.loc['M1', 'pr_auc']:.3f}, {tm.loc['M2', 'pr_auc']:.3f} and {tm.loc['M3', 'pr_auc']:.3f} (F1-score {tm.loc['M1', 'f1']:.3f}, {tm.loc['M2', 'f1']:.3f} and {tm.loc['M3', 'f1']:.3f}) on the complete test {'sample' if REDUCED else 'partition'}. "
                          f"The ranking of the three representations by PR-AUC was {'unchanged' if order_all else 'different'}. "
                          f"On the reduced test set, the paired PR-AUC difference between M2 and M1 was {sg(d21[0])} (95\\% CI [{sg(d21[1])}, {sg(d21[2])}], which {excl(d21)}) and between M3 and M2 {sg(d32[0])} "
                          f"(95\\% CI [{sg(d32[1])}, {sg(d32[2])}], which {excl(d32)}); for the F1-score the differences were {sg(f21[0])} (CI {excl(f21)}) and {sg(f32[0])} (CI {excl(f32)}).")

vers = dict(l.strip().split("=") for l in open(f"{R}/versions.txt"))
best = json.load(open(f"{R}/results.json"))
hp = "; ".join(f"{k}: $C={v['C']}$, class weight {v['class_weight']}" for k, v in best.items() if k in ("M1", "M2", "M3"))

macros = {"TxtMainSummary": main_sum, "TxtRQone": v21 + ". " + interp1, "TxtRQtwo": v32 + ". " + interp2 +
          " Compared with the metrics alone, " + v31[0].lower() + v31[1:] + ".",
          "TxtRQthree": rq3, "TxtSuppl": suppl, "TxtTokens": tokens, "TxtAbstract": abstract, "TxtConclusion": concl,
          "TxtHyper": hp, "TxtGB": gb_text, "TxtPractical": practical, "TxtDup": dup_text or "\\tbd{run near_duplicates.py}", "TxtDedup": dedup_text or "\\tbd{run near_duplicates.py}", "PyVer": vers["python"], "SkVer": vers["sklearn"], "NpVer": vers["numpy"], "PdVer": vers["pandas"]}
write("results_text.tex", "% generated by make_tables.py - do not edit by hand\n" +
      "\n".join(f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in macros.items()) + "\n")
print("written: table_metrics.tex table_main.tex table_pairwise.tex table_extra.tex table_tokens.tex results_text.tex")
