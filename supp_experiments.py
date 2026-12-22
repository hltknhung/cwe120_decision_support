"""
Completes Table 2: all measures for the supplementary configurations
  M1s-LR (10 structural metrics, LR C=0.1, no class weight)
  M1-GB  (21 metrics, HistGradientBoostingClassifier defaults, seed 42)
  M1s-GB (10 structural metrics, same GB)
with exactly the features, standardisation and threshold rule of experiments_cwe120.py.
Reports precision, recall, F1, MCC, ROC-AUC and PR-AUC on the test partition, with 95% bootstrap
intervals (1,000 resamples) for F1 and PR-AUC, and checks them against the values already in the paper.
Run: CSV_PATH=vdisc_clean.csv python supp_experiments.py
Outputs: results_supp/supp_metrics.csv, results_supp/table2_supp_rows.tex, results_supp/log
"""
import os, time
import numpy as np, pandas as pd, scipy.sparse as sp
from multiprocessing import Pool
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (average_precision_score, roc_auc_score, precision_recall_curve,
                             precision_score, recall_score, f1_score, matthews_corrcoef)
from experiments_cwe120 import static_metrics, CODE_COL, TARGET, SEED

CSV_PATH = os.environ.get("CSV_PATH", "vdisc_clean.csv")
N_BOOT = int(os.environ.get("N_BOOT", 1000))
OUT = "results_supp"; os.makedirs(OUT, exist_ok=True)
PAPER = {"M1s-LR": dict(f1=0.173, pr_auc=0.098), "M1-GB": dict(f1=0.424, pr_auc=0.309), "M1s-GB": dict(f1=0.210, pr_auc=0.128)}
t0 = time.time(); log = lambda *a: print(f"[{time.time() - t0:6.0f}s]", *a, flush=True)

cache = f"{OUT}/metrics_raw.npy"
df = pd.read_csv(CSV_PATH, usecols=[CODE_COL, TARGET, "split"])
y = df[TARGET].values.astype(int)
spc = df["split"].astype(str).str.lower()
tr, va, te = (spc == "train").values, spc.isin(["validate", "validation", "val"]).values, (spc == "test").values
if os.path.exists(cache):
    Mraw = np.load(cache); log("loaded metrics")
else:
    with Pool() as p:
        Mraw = np.array(list(p.imap(static_metrics, df[CODE_COL], chunksize=5000)), dtype=np.float64)
    np.save(cache, Mraw); log("metrics computed")
del df
M = np.log1p(Mraw)
M = np.clip(StandardScaler().fit(M[tr]).transform(M), -5, 5).astype(np.float32)   # identical to the original
ytr, yva, yte = y[tr], y[va], y[te]

def f1_threshold(s, yy):
    pr, rc, th = precision_recall_curve(yy, s)
    return float(th[np.argmax(2 * pr[:-1] * rc[:-1] / np.maximum(pr[:-1] + rc[:-1], 1e-12))])

runs = {}
X1s = {k: sp.csr_matrix(M[m][:, :10]) for k, m in (("tr", tr), ("va", va), ("te", te))}
lr = LogisticRegression(C=0.1, class_weight=None, solver="lbfgs", max_iter=300).fit(X1s["tr"], ytr)
runs["M1s-LR"] = (lr.decision_function(X1s["va"]), lr.decision_function(X1s["te"])); log("M1s-LR fitted")
for name, cols in (("M1-GB", slice(0, 21)), ("M1s-GB", slice(0, 10))):
    gb = HistGradientBoostingClassifier(random_state=SEED).fit(M[tr][:, cols], ytr)
    runs[name] = (gb.predict_proba(M[va][:, cols])[:, 1], gb.predict_proba(M[te][:, cols])[:, 1])
    log(name, "fitted, iterations", gb.n_iter_)

rows, n = [], len(yte); brng = np.random.default_rng(SEED + 1); yb = yte.astype(bool)
boots = [brng.integers(0, n, n) for _ in range(N_BOOT)]
for name, (sv, st) in runs.items():
    thr = f1_threshold(sv, yva); pred = st >= thr
    f1b, apb = [], []
    for bi in boots:
        p_, t_ = pred[bi], yb[bi]; tp = (p_ & t_).sum()
        f1b.append(2 * tp / max(2 * tp + (p_ & ~t_).sum() + (~p_ & t_).sum(), 1)); apb.append(average_precision_score(t_, st[bi]))
    rows.append(dict(config=name, threshold=thr, precision=precision_score(yte, pred, zero_division=0), recall=recall_score(yte, pred),
                     f1=f1_score(yte, pred), f1_lo=np.percentile(f1b, 2.5), f1_hi=np.percentile(f1b, 97.5),
                     mcc=matthews_corrcoef(yte, pred), roc_auc=roc_auc_score(yte, st), pr_auc=average_precision_score(yte, st),
                     pr_lo=np.percentile(apb, 2.5), pr_hi=np.percentile(apb, 97.5)))
R = pd.DataFrame(rows).set_index("config"); R.round(4).to_csv(f"{OUT}/supp_metrics.csv"); print(R.round(4).to_string())
for c, ref in PAPER.items():
    for k, v in ref.items():
        flag = "OK" if abs(R.loc[c, k] - v) <= 0.005 else "DIFFERS"
        print(f"check {c} {k}: new {R.loc[c, k]:.4f} vs paper {v:.3f} -> {flag}")
lab = {"M1s-LR": "M1s structural only, LR", "M1-GB": "M1 metrics, GB", "M1s-GB": "M1s structural only, GB"}
open(f"{OUT}/table2_supp_rows.tex", "w").write("\n".join(
    f"{lab[c]} & {x.precision:.3f} & {x.recall:.3f} & {x.f1:.3f} [{x.f1_lo:.3f}, {x.f1_hi:.3f}] & {x.mcc:.3f} & {x.roc_auc:.3f} & "
    f"{x.pr_auc:.3f} [{x.pr_lo:.3f}, {x.pr_hi:.3f}] \\\\" for c, x in R.iterrows()) + "\n")
log("done")
