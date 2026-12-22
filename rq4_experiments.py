"""
RQ4 experiments for the KES-IDT paper (rule baseline + cost-sensitive decisions).

The original run kept only aggregated tables, not per-function validation scores, so this
script retrains ONLY the three models already selected in the paper (no grid search):
    M1: C=10, no class weight   M2: C=1, balanced   M3: C=10, no class weight
with exactly the same features, vocabulary sample (seed 42) and solver as experiments_cwe120.py,
and checks that the test PR-AUC reproduces the paper (0.2681 / 0.3904 / 0.4224).

  Experiment A  rule baselines R-any (any of 11 risky APIs) and R-copy (8 copy/format APIs)
                versus M1, M2, M3 at their validation-F1 thresholds.
  Experiment B  for every model and cost ratio r, the threshold minimising FP + r*FN on the
                VALIDATION partition is applied once to the untouched TEST partition.
  Experiment C  expected cost, review workload, recall, and paired bootstrap intervals
                (1,000 resamples) for cost differences, including the trivial policies.

Run (Colab or local, same folder as experiments_cwe120.py and vdisc_clean.csv):
    CSV_PATH=vdisc_clean.csv python rq4_experiments.py
Outputs: table_rq4.tex, fig_rq4_cost.png, results_rq4.tex, results_rq4/*.csv, results_rq4/scores_val_test.npz
Runtime: dominated by feature extraction (same as the original run, but only 3 model fits).
"""
import os, json, re, time
import numpy as np, pandas as pd, scipy.sparse as sp
from multiprocessing import Pool
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import average_precision_score, precision_recall_curve
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from experiments_cwe120 import (static_metrics, prep, TOK, CODE_COL, TARGET, SEED, K, MIN_DF, NGRAM,
                                STRUCT, CALLS, RISKY_CALLS)

CSV_PATH = os.environ.get("CSV_PATH", "vdisc_clean.csv")
FIT_SAMPLE = int(os.environ.get("FIT_SAMPLE", 100_000))
N_BOOT = int(os.environ.get("N_BOOT", 1000))
OUT = "results_rq4"; os.makedirs(OUT, exist_ok=True)
SELECTED = {"M1": dict(C=10, class_weight=None), "M2": dict(C=1, class_weight="balanced"),
            "M3": dict(C=10, class_weight=None)}
PAPER_PR_AUC = {"M1": 0.2681, "M2": 0.3904, "M3": 0.4224}
RATIOS = [1, 1.5, 2, 3, 5, 10, 20, 50, 100]
TABLE_RATIOS = [2, 5, 10, 20]
COPY_CALLS = ["strcpy", "strcat", "sprintf", "gets", "memcpy", "memmove", "scanf", "strncpy"]
POL = ["No alert", "Flag all", "R-any", "R-copy", "M1", "M2", "M3"]
t0 = time.time()
log = lambda *a: print(f"[{time.time() - t0:7.0f}s]", *a, flush=True)

# ------------------------------------------------------------------ features (identical to experiments_cwe120.py)
cache = f"{OUT}/scores_val_test.npz"
df = pd.read_csv(CSV_PATH)
y = df[TARGET].values.astype(int)
spc = df["split"].astype(str).str.lower()
tr, va, te = (spc == "train").values, spc.isin(["validate", "validation", "val"]).values, (spc == "test").values
idx = {"tr": np.where(tr)[0], "va": np.where(va)[0], "te": np.where(te)[0]}
rng = np.random.default_rng(SEED)                       # same RNG sequence as the original script
log("sizes", {k: len(v) for k, v in idx.items()})

if os.path.exists(cache):
    z = np.load(cache, allow_pickle=True); S = {k: z[k] for k in z.files}
    calls_raw = S.pop("calls_raw"); log("loaded scores from", cache)
else:
    with Pool() as p:
        Mraw = np.array(list(p.imap(static_metrics, df[CODE_COL], chunksize=5000)), dtype=np.float64)
    calls_raw = Mraw[:, 10:21].astype(np.int32)         # raw API-call counts (for the rules)
    M = np.clip(StandardScaler().fit(np.log1p(Mraw[tr])).transform(np.log1p(Mraw)), -5, 5).astype(np.float32)
    del Mraw; log("metrics done")
    vec = TfidfVectorizer(preprocessor=prep, token_pattern=TOK.pattern, lowercase=False, ngram_range=NGRAM,
                          max_features=K, min_df=MIN_DF, sublinear_tf=True, dtype=np.float32)
    fit_idx = idx["tr"] if FIT_SAMPLE in (0, None) or FIT_SAMPLE >= len(idx["tr"]) else rng.choice(idx["tr"], FIT_SAMPLE, replace=False)
    vec.fit(df[CODE_COL].iloc[fit_idx]); log("tf-idf fitted")
    X2 = {k: sp.vstack([vec.transform(df[CODE_COL].iloc[ix[i:i + 100_000]]) for i in range(0, len(ix), 100_000)], format="csr")
          for k, ix in idx.items()}
    log("tf-idf transformed")
    X1 = {k: sp.csr_matrix(M[ix]) for k, ix in idx.items()}
    Xs = {"M1": X1, "M2": X2, "M3": {k: sp.hstack([X2[k], X1[k]], format="csr") for k in idx}}
    S = {}
    for c, hp in SELECTED.items():
        m = LogisticRegression(solver="lbfgs", max_iter=300, **hp).fit(Xs[c]["tr"], y[idx["tr"]])
        S[f"{c}_va"], S[f"{c}_te"] = m.decision_function(Xs[c]["va"]), m.decision_function(Xs[c]["te"])
        log(c, "fitted; test PR-AUC", round(average_precision_score(y[idx["te"]], S[f"{c}_te"]), 4),
            "(paper", PAPER_PR_AUC[c], ")")
    np.savez_compressed(cache, calls_raw=np.minimum(calls_raw, 255).astype(np.uint8), **S)
del df

yva, yte = y[idx["va"]].astype(bool), y[idx["te"]].astype(bool)
n, P = len(yte), int(yte.sum())
has = calls_raw > 0
col = {f: i for i, f in enumerate(RISKY_CALLS)}
rules = {"R-any": has.any(axis=1), "R-copy": has[:, [col[f] for f in COPY_CALLS]].any(axis=1)}

# reproducibility check against the paper
repro = {c: average_precision_score(yte, S[f"{c}_te"]) for c in SELECTED}
pd.Series(repro).round(4).to_csv(f"{OUT}/reproduction_pr_auc.csv")
for c, v in repro.items():
    if abs(v - PAPER_PR_AUC[c]) > 0.005:
        print(f"WARNING: {c} test PR-AUC {v:.4f} differs from the paper ({PAPER_PR_AUC[c]}); check data order/settings")

def counts(pred, yy):
    return int((pred & yy).sum()), int((pred & ~yy).sum()), int((~pred & yy).sum())

def thr_min_cost(s, yy, r):
    """threshold (predict s >= t) minimising FP + r*FN on (s, yy); +inf = flag nothing."""
    o = np.argsort(-s, kind="stable"); ss, yo = s[o], yy[o]
    tp, fp = np.cumsum(yo), np.cumsum(~yo); last = np.r_[ss[1:] != ss[:-1], True]
    cost = fp[last] + r * (yo.sum() - tp[last]); k = int(np.argmin(cost))
    return np.inf if r * yo.sum() <= cost[k] else ss[last][k]

def thr_f1(s, yy):
    pr, rc, th = precision_recall_curve(yy, s)
    return th[np.argmax(2 * pr[:-1] * rc[:-1] / np.maximum(pr[:-1] + rc[:-1], 1e-12))]

# ------------------------------------------------------------------ Experiment A: rules vs models (F1 thresholds)
A = []
f1thr = {c: thr_f1(S[f"{c}_va"], yva) for c in SELECTED}
predA = {"R-any": rules["R-any"][idx["te"]], "R-copy": rules["R-copy"][idx["te"]],
         **{c: S[f"{c}_te"] >= f1thr[c] for c in SELECTED}}
for k, pv in predA.items():
    tp, fp, fn = counts(pv, yte)
    A.append(dict(policy=k, precision=tp / max(tp + fp, 1), recall=tp / P, f1=2 * tp / max(2 * tp + fp + fn, 1),
                  flagged_pct=100 * pv.mean(), alerts_per_tp=(tp + fp) / max(tp, 1),
                  pr_auc=average_precision_score(yte, S[f"{k}_te"]) if k in SELECTED else np.nan))
A = pd.DataFrame(A).set_index("policy"); A.round(4).to_csv(f"{OUT}/expA_rules.csv")
# strata: functions without a copy/format call
nocopy = ~rules["R-copy"][idx["te"]]
strata = {c: dict(n=int(nocopy.sum()), pos=int(yte[nocopy].sum()),
                  recall=(predA[c][nocopy] & yte[nocopy]).sum() / max(yte[nocopy].sum(), 1),
                  pr_auc=average_precision_score(yte[nocopy], S[f"{c}_te"][nocopy]) if 0 < yte[nocopy].sum() < nocopy.sum() else np.nan)
          for c in SELECTED}
pd.DataFrame(strata).T.round(4).to_csv(f"{OUT}/expA_strata_nocopy.csv")

# ------------------------------------------------------------------ Experiments B + C: validation-selected cost thresholds
brng = np.random.default_rng(SEED + 5)
def boot_sums(vecs, chunk=100):
    V = np.vstack(vecs).astype(np.float32).T; out = []
    for s0 in range(0, N_BOOT, chunk):
        W = np.vstack([np.bincount(brng.integers(0, n, n), minlength=n) for _ in range(min(chunk, N_BOOT - s0))]).astype(np.float32)
        out.append(W @ V)
    return np.vstack(out)

B, D = [], []
for r in RATIOS:
    pred = {"No alert": np.zeros(n, bool), "Flag all": np.ones(n, bool),
            "R-any": predA["R-any"], "R-copy": predA["R-copy"]}
    thr = {}
    for c in SELECTED:
        thr[c] = thr_min_cost(S[f"{c}_va"], yva, r); pred[c] = S[f"{c}_te"] >= thr[c]
    triv = min(r * P, n - P)
    cv = {}
    for k in POL:
        tp, fp, fn = counts(pred[k], yte); cost = fp + r * fn
        cv[k] = (pred[k] & ~yte).astype(np.float32) + r * (~pred[k] & yte).astype(np.float32)
        B.append(dict(r=r, policy=k, threshold=thr.get(k, np.nan), TP=tp, FP=fp, FN=fn, recall=tp / P,
                      precision=tp / max(tp + fp, 1), alerts_per_1000=1000 * pred[k].mean(),
                      cost_per_1000=1000 * cost / n, norm_cost=cost / triv))
    best_model = min(SELECTED, key=lambda c: cv[c].sum()); best_rule = min(("R-any", "R-copy"), key=lambda c: cv[c].sum())
    best_triv = "No alert" if r * P <= n - P else "Flag all"
    comps = [("M2", "M1"), ("M3", "M2"), (best_model, best_rule), (best_model, best_triv)]
    BS = boot_sums([cv[a] - cv[b] for a, b in comps]) / n * 1000
    for j, (a, b) in enumerate(comps):
        d = BS[:, j]
        D.append(dict(r=r, comparison=f"{a} - {b}", diff_per_1000=(cv[a] - cv[b]).sum() / n * 1000,
                      lo=np.percentile(d, 2.5), hi=np.percentile(d, 97.5),
                      p=min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean()))))
B = pd.DataFrame(B); B.round(4).to_csv(f"{OUT}/expB_costs.csv", index=False)
D = pd.DataFrame(D); D.round(4).to_csv(f"{OUT}/expC_cost_differences.csv", index=False)

# ------------------------------------------------------------------ figure
plt.figure(figsize=(6, 2.6))
sty = {"R-any": ("#999999", ":"), "R-copy": ("#8172B2", "-."), "M1": ("#4C72B0", "-"), "M2": ("#DD8452", "--"), "M3": ("#55A868", "-")}
for k, (c_, ls) in sty.items():
    d = B[B.policy == k]; plt.plot(d.r, d.norm_cost, ls, color=c_, marker="o", ms=3, lw=1.6, label=k)
plt.axhline(1, color="gray", lw=1, ls=":", label="Better trivial policy")
plt.xscale("log"); plt.xticks(RATIOS, [f"{r:g}" for r in RATIOS])
plt.xlabel(r"Relative cost ratio $r=C_{FN}/C_{FP}$"); plt.ylabel("Normalised cost")
plt.ylim(0, max(1.6, min(3, B[B.policy.isin(list(sty))].norm_cost.max() * 1.05)))
plt.legend(fontsize=7, ncol=2, frameon=False); plt.grid(alpha=0.25, which="both"); plt.tight_layout()
plt.savefig("fig_rq4_cost.png", dpi=300)

# ------------------------------------------------------------------ LaTeX table (A + B)
f3 = lambda v: "---" if pd.isna(v) else f"{v:.3f}"
rows = []
for k in POL:
    a = A.loc[k] if k in A.index else None
    if a is None:
        a = pd.Series(dict(precision=np.nan if k == "No alert" else P / n, recall=0.0 if k == "No alert" else 1.0,
                           flagged_pct=0.0 if k == "No alert" else 100.0))
    cells = [f3(a.precision), f3(a.recall),
             f"{a.flagged_pct:.1f}"]
    for r in TABLE_RATIOS:
        b = B[(B.r == r) & (B.policy == k)].iloc[0]
        best = B[(B.r == r)].norm_cost.min()
        v = f"{b.norm_cost:.3f}"; cells.append(f"\\textbf{{{v}}}" if abs(b.norm_cost - best) < 1e-9 else v)
    rows.append(f"{k} & " + " & ".join(cells) + " \\\\")
open("table_rq4.tex", "w").write(r"""\begin{table}[t]
\centering
\caption{Rule baselines and learned representations on the test partition. Left: precision, recall and share of functions flagged (rules: fixed; models: validation-F1 threshold). Right: normalised expected cost $(\mathrm{FP}+r\,\mathrm{FN})$ divided by the cost of the better trivial policy, with each model's threshold re-selected on the validation partition for every $r$; bold = lowest cost.}\label{tab:rq4}
\footnotesize
\resizebox{\linewidth}{!}{%
\begin{tabular}{lccc""" + "c" * len(TABLE_RATIOS) + r"""}
\toprule
 & \multicolumn{3}{c}{Experiment A} & \multicolumn{""" + str(len(TABLE_RATIOS)) + r"""}{c}{Experiment B: normalised cost} \\
Policy & Precision & Recall & Flagged (\%) & """ + " & ".join(f"$r={r:g}$" for r in TABLE_RATIOS) + r""" \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}}
\end{table}
""")

# ------------------------------------------------------------------ result sentences
def dtx(r, comp):
    x = D[(D.r == r) & (D.comparison == comp)]
    if not len(x): return "n/a"
    x = x.iloc[0]; return f"${x.diff_per_1000:+.1f}$ [${x.lo:+.1f}$, ${x.hi:+.1f}$]"
win = {r: B[(B.r == r)].sort_values("norm_cost").iloc[0].policy for r in RATIOS}
rc, m3 = A.loc["R-copy"], A.loc["M3"]
b10 = B[B.r == 10].set_index("policy")
best10 = min(SELECTED, key=lambda c: b10.loc[c, "norm_cost"])
br10 = min(("R-any", "R-copy"), key=lambda c: b10.loc[c, "norm_cost"])
macros = {
    "RqRepro": (("Retraining the three selected models reproduced the reported test PR-AUC ("
                 if all(abs(repro[c] - PAPER_PR_AUC[c]) <= 0.005 for c in SELECTED) else
                 "\\textcolor{red}{Retraining did NOT reproduce the reported PR-AUC} (") +
                ", ".join(f"{c} {repro[c]:.3f}" for c in SELECTED) + ")."),
    "RqExpA": (f"The rule R-copy flags {rc.flagged_pct:.1f}\\% of the functions and reaches recall {rc.recall:.3f} at precision {rc.precision:.3f}; "
               f"R-any reaches recall {A.loc['R-any'].recall:.3f} at precision {A.loc['R-any'].precision:.3f}. "
               f"At its F1 threshold, M3 flags {m3.flagged_pct:.1f}\\% with recall {m3.recall:.3f} and precision {m3.precision:.3f}. "
               f"Among the {strata['M3']['n']:,} test functions without a copy or format call ({strata['M3']['pos']:,} labelled), "
               f"recall was {strata['M1']['recall']:.3f} (M1), {strata['M2']['recall']:.3f} (M2) and {strata['M3']['recall']:.3f} (M3)."),
    "RqExpB": ("With thresholds re-selected on validation data for each cost ratio, the lowest-cost policy on the test partition was "
               + "; ".join(f"{win[r]} at $r={r:g}$" for r in RATIOS) + "."),
    "RqExpC": (f"At $r=10$, {best10} cost {b10.loc[best10, 'cost_per_1000']:.1f} per 1,000 functions with {b10.loc[best10, 'alerts_per_1000']:.0f} alerts per 1,000 "
               f"and recall {b10.loc[best10, 'recall']:.3f}; the paired bootstrap difference (per 1,000 functions, 95\\% CI) was "
               f"{dtx(10, f'{best10} - {br10}')} against the better rule ({br10}), "
               f"{dtx(10, 'M3 - M2')} for M3 minus M2, and {dtx(10, 'M2 - M1')} for M2 minus M1."),
}
open("results_rq4.tex", "w").write("% generated by rq4_experiments.py - do not edit by hand\n" +
                                   "\n".join(f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in macros.items()) + "\n")
log("done"); print(A.round(3).to_string()); print(B.round(3).to_string()); print(D.round(3).to_string())
