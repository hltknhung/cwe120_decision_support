"""
LightGBM in the decision analysis (RQ4), added after the supervisor's review.

Part A  Retrains LightGBM on M1, M2 and M3 with exactly the settings of step3_experiments.py (Part 4) and keeps the
        per-function validation and test scores (step 3 kept only aggregated metrics). The test PR-AUC is checked
        against the archived lightgbm.csv (0.308 / 0.513 / 0.524).
Part B  Cost mode with LightGBM added: for each LightGBM model and r in {1, ..., 100} the threshold that minimizes
        the validation cost is applied once to the test set, as for LR. Paired bootstrap cost differences
        (1,000 resamples, same indices for every policy) for best LightGBM - FF-120, best LightGBM - best LR, and the
        comparisons already reported (best LR - FF-120, LR M3 - LR M2).
Part C  Capacity mode with LightGBM added: recall and precision in the top 0.5-10% of the test functions.
Part D  New Fig. 2 and a draft of Table 3.

Inputs:  CSV_PATH (vdisc_clean.csv), STEP3_DIR (outputs of step3_experiments.py: scores_seed42.npz with the LR scores
         and flawfinder_test.npz). Outputs go to OUT (default results_rq4_lgb). Finished parts are skipped on a re-run.
Run:     CSV_PATH=vdisc_clean.csv STEP3_DIR=results_step3 OUT=results_rq4_lgb python rq4_lightgbm.py
         (CHECK_ALIGNMENT=0 skips the check that the archived scores match the CSV rows; only for test data.)
Time:    about 4 h on a Colab CPU runtime (LightGBM on M2 and M3 dominates).
"""
import os, time, gc
import numpy as np, pandas as pd, scipy.sparse as sp
from multiprocessing import Pool
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import average_precision_score, precision_recall_curve, f1_score
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from experiments_cwe120 import static_metrics, prep, TOK, CODE_COL, TARGET, SEED, K, MIN_DF, NGRAM, RISKY_CALLS

CSV_PATH = os.environ.get("CSV_PATH", "vdisc_clean.csv")
STEP3_DIR = os.environ.get("STEP3_DIR", "results_step3")
OUT = os.environ.get("OUT", "results_rq4_lgb"); os.makedirs(OUT, exist_ok=True)
FIT_SAMPLE = int(os.environ.get("FIT_SAMPLE", 100_000))
N_BOOT = int(os.environ.get("N_BOOT", 1000))
LGB_ROUNDS = int(os.environ.get("LGB_ROUNDS", 1000))
RATIOS = [1, 1.5, 2, 3, 5, 10, 20, 50, 100]
BUDGETS = [0.005, 0.01, 0.02, 0.03, 0.05, 0.075, 0.10]
COPY_CALLS = ["strcpy", "strcat", "sprintf", "gets", "memcpy", "memmove", "scanf", "strncpy"]
ARCHIVED_PR_AUC = {"M1": 0.3084, "M2": 0.5130, "M3": 0.5237}      # paper_results/step3/lightgbm.csv
t0 = time.time()
def log(*a):
    msg = f"[{time.time() - t0:7.0f}s] " + " ".join(str(x) for x in a); print(msg, flush=True)
    open(f"{OUT}/log.txt", "a").write(msg + "\n")

df = pd.read_csv(CSV_PATH, usecols=[CODE_COL, TARGET, "split"])
y = df[TARGET].values.astype(int)
spc = df["split"].astype(str).str.lower()
idx = {"tr": np.where(spc == "train")[0], "va": np.where(spc.isin(["validate", "validation", "val"]))[0],
       "te": np.where(spc == "test")[0]}
ytr, yva, yte = y[idx["tr"]], y[idx["va"]], y[idx["te"]]
yteb = yte.astype(bool); n, P = len(yte), int(yte.sum())
log("sizes", {k: len(v) for k, v in idx.items()}, "test positives", P)

# The archived LR and Flawfinder scores follow the row order of vdisc_clean.csv. Check the alignment before training,
# so that a CSV in a different order stops the run at once instead of after four hours.
if os.environ.get("CHECK_ALIGNMENT", "1") == "1":
    _z = np.load(f"{STEP3_DIR}/scores_seed42.npz"); _f = np.load(f"{STEP3_DIR}/flawfinder_test.npz")
    _ap = {c: average_precision_score(yte, _z[f"{c}_te"]) for c in ("M1", "M2", "M3")}
    _ff = ((_f["lv120"] >= 1) & yteb).sum() / P
    log("alignment check: LR test PR-AUC", {c: round(v, 4) for c, v in _ap.items()}, "(expected 0.268 / 0.390 / 0.423);",
        "FF-120 recall", round(_ff, 4), "(expected 0.8485)")
    if not (abs(_ap["M1"] - 0.268) < 0.002 and abs(_ap["M2"] - 0.3903) < 0.002 and abs(_ap["M3"] - 0.423) < 0.002
            and abs(_ff - 0.8485) < 0.001):
        raise SystemExit("The archived scores do not match the rows of CSV_PATH (different row order or data). "
                         "Rebuild vdisc_clean.csv from the other data source (OSF HDF5 files or the Hugging Face copy), "
                         "the way it was built for the step-3 run, and run again.")

# ================================================================== Part A: LightGBM scores (same features and settings as step 3)
def score_file(c): return f"{OUT}/lgb_scores_{c}.npz"
if not all(os.path.exists(score_file(c)) for c in ("M1", "M2", "M3")):
    import lightgbm as lgb
    with Pool() as p:
        Mraw = np.array(list(p.imap(static_metrics, df[CODE_COL], chunksize=5000)), dtype=np.float64)
    M = np.clip(StandardScaler().fit(np.log1p(Mraw[idx["tr"]])).transform(np.log1p(Mraw)), -5, 5).astype(np.float32)
    del Mraw; log("metrics done")
    X1 = {k: sp.csr_matrix(M[ix]) for k, ix in idx.items()}
    rng = np.random.default_rng(SEED)                                   # same vocabulary sample as the paper (seed 42)
    fit_idx = idx["tr"] if FIT_SAMPLE >= len(idx["tr"]) else rng.choice(idx["tr"], FIT_SAMPLE, replace=False)
    vec = TfidfVectorizer(preprocessor=prep, token_pattern=TOK.pattern, lowercase=False, ngram_range=NGRAM,
                          max_features=K, min_df=MIN_DF, sublinear_tf=True, dtype=np.float32)
    vec.fit(df[CODE_COL].iloc[fit_idx])
    X2 = {k: sp.vstack([vec.transform(df[CODE_COL].iloc[ix[i:i + 100_000]]) for i in range(0, len(ix), 100_000)], format="csr")
          for k, ix in idx.items()}
    log("tf-idf done")
    Xs = {"M1": lambda: X1, "M2": lambda: X2, "M3": lambda: {k: sp.hstack([X2[k], X1[k]], format="csr") for k in idx}}
    rows = []
    for c in ("M1", "M2", "M3"):
        if os.path.exists(score_file(c)):
            continue
        X = Xs[c]()
        clf = lgb.LGBMClassifier(n_estimators=LGB_ROUNDS, learning_rate=0.1, num_leaves=63, min_child_samples=50,
                                 colsample_bytree=0.5, max_bin=63, random_state=SEED, n_jobs=-1, verbose=-1)
        clf.fit(X["tr"].astype(np.float32), ytr, eval_set=[(X["va"].astype(np.float32), yva)], eval_metric="average_precision",
                callbacks=[lgb.early_stopping(50, verbose=False)])
        sv, st = clf.predict_proba(X["va"])[:, 1], clf.predict_proba(X["te"])[:, 1]
        np.savez_compressed(score_file(c), va=sv, te=st, rounds=int(clf.best_iteration_ or LGB_ROUNDS))
        ap = average_precision_score(yte, st)
        log(c, "LightGBM done; rounds", clf.best_iteration_, "test PR-AUC", round(ap, 4), "(archived", ARCHIVED_PR_AUC[c], ")")
        del X, clf; gc.collect()
    del df; gc.collect()

# ================================================================== shared helpers
def f1_thr(s, yy):
    pr, rc, th = precision_recall_curve(yy, s)
    return float(th[np.argmax(2 * pr[:-1] * rc[:-1] / np.maximum(pr[:-1] + rc[:-1], 1e-12))])
def cost_thr(s, yy, r):                                                 # identical to step3_experiments.py
    o = np.argsort(-s, kind="stable"); ss, yo = s[o], yy[o].astype(bool)
    tp, fp = np.cumsum(yo), np.cumsum(~yo); last = np.r_[ss[1:] != ss[:-1], True]
    c = fp[last] + r * (yo.sum() - tp[last]); k = int(np.argmin(c))
    return np.inf if r * yo.sum() <= c[k] else ss[last][k]
brng = np.random.default_rng(SEED + 9); BOOT = [brng.integers(0, n, n) for _ in range(N_BOOT)]   # same resamples as step 3
def boot_ci(stat):
    v = np.array([stat(bi) for bi in BOOT]); return np.percentile(v, 2.5), np.percentile(v, 97.5), v

Z = np.load(f"{STEP3_DIR}/scores_seed42.npz")
S = {f"LR {c}": (Z[f"{c}_va"], Z[f"{c}_te"]) for c in ("M1", "M2", "M3")}
for c in ("M1", "M2", "M3"):
    z = np.load(score_file(c)); S[f"LGB {c}"] = (z["va"], z["te"])
LR = [k for k in S if k.startswith("LR")]; LG = [k for k in S if k.startswith("LGB")]
ff = np.load(f"{STEP3_DIR}/flawfinder_test.npz")
ffscore = ff["lv120"].astype(float) + ff["n120"] / 1000.0
has = Z["calls_te"] > 0; col = {f: i for i, f in enumerate(RISKY_CALLS)}
RULES = {"R-any": has.any(axis=1), "R-copy": has[:, [col[f] for f in COPY_CALLS]].any(axis=1), "FF-120": ff["lv120"] >= 1}

# check against the archived step-3 results
chk = pd.DataFrame([dict(model=k, test_pr_auc=average_precision_score(yte, S[k][1]),
                         f1_at_f1_threshold=f1_score(yte, S[k][1] >= f1_thr(S[k][0], yva))) for k in S])
chk.round(4).to_csv(f"{OUT}/check_scores.csv", index=False); log("score check\n" + chk.round(4).to_string(index=False))

# labelled functions not flagged by FF-120 (as in Section 4.2)
miss = ~RULES["FF-120"]
pd.DataFrame([dict(model=k, recall_on_not_ff120=(S[k][1][miss] >= f1_thr(S[k][0], yva))[yteb[miss]].mean()) for k in S]) \
  .round(4).to_csv(f"{OUT}/strata_not_FF-120.csv", index=False)

# ================================================================== Part B: cost mode
B, D = [], []
for r in RATIOS:
    pred = {"No alert": np.zeros(n, bool), **RULES}
    for k in S: pred[k] = S[k][1] >= cost_thr(S[k][0], yva, r)
    cv = {k: (v & ~yteb).astype(np.float32) + r * (~v & yteb).astype(np.float32) for k, v in pred.items()}
    triv = min(r * P, n - P)
    for k, v in pred.items():
        tp = int((v & yteb).sum()); fp = int((v & ~yteb).sum())
        B.append(dict(r=r, policy=k, recall=tp / P, precision=tp / max(tp + fp, 1), alerts_per_1000=1000 * v.mean(),
                      cost_per_1000=1000 * cv[k].sum() / n, norm_cost=cv[k].sum() / triv))
    blr = min(LR, key=lambda k: cv[k].sum()); blg = min(LG, key=lambda k: cv[k].sum())
    for a, b in ((blg, "FF-120"), (blg, blr), (blr, "FF-120"), ("LR M3", "LR M2"), ("LGB M3", "LGB M2")):
        d = cv[a] - cv[b]; lo, hi, v = boot_ci(lambda bi: d[bi].mean() * 1000)
        D.append(dict(r=r, comparison=f"{a} - {b}", diff_per_1000=d.mean() * 1000, lo=lo, hi=hi,
                      p=min(1.0, 2 * min((v <= 0).mean(), (v >= 0).mean()))))
B = pd.DataFrame(B); D = pd.DataFrame(D)
B.round(4).to_csv(f"{OUT}/costs_with_lightgbm.csv", index=False); D.round(4).to_csv(f"{OUT}/cost_differences_with_lightgbm.csv", index=False)
log("cost mode done")

# ================================================================== Part C: capacity mode
R = []
for k in list(S) + ["Flawfinder"]:
    o = np.argsort(-(ffscore if k == "Flawfinder" else S[k][1]), kind="stable")
    for b_ in BUDGETS:
        m = int(round(b_ * n)); tp = int(yteb[o[:m]].sum())
        R.append(dict(config=k, budget=b_, reviewed=m, found=tp, recall=tp / P, precision=tp / m))
R = pd.DataFrame(R); R.round(4).to_csv(f"{OUT}/review_budgets_with_lightgbm.csv", index=False)
log("capacity mode done")

# ================================================================== Part D: Fig. 2 and draft Table 3
cand = ["R-any", "R-copy", "FF-120"] + LR + LG
W = B[B.policy.isin(cand)].pivot(index="r", columns="policy", values="norm_cost")[cand]
T = []
for r in RATIOS:
    w = W.loc[r]; blr = w[LR].idxmin(); blg = w[LG].idxmin(); b = B[(B.r == r) & (B.policy == blg)].iloc[0]
    dd = {row.comparison: row for row in D[D.r == r].itertuples()}
    T.append(dict(r=r, cheapest=w.idxmin(), cheapest_cost=w.min(), best_lr=blr, best_lr_cost=w[blr], best_lgb=blg,
                  best_lgb_cost=w[blg], lgb_alerts_per_1000=b.alerts_per_1000, lgb_recall=b.recall, ff120_cost=w["FF-120"],
                  lgb_minus_ff=dd[f"{blg} - FF-120"], lgb_minus_lr=dd[f"{blg} - {blr}"]))
fmt = lambda x: f"{x.diff_per_1000:+.1f} [{x.lo:+.1f}, {x.hi:+.1f}]".replace("-", "$-$")
with open(f"{OUT}/table_decision_map_lgb.tex", "w") as f:
    f.write("% r & cheapest & cost & best LR & cost & best LightGBM & cost & alerts/1000 & recall & FF-120 cost & LGB-FF [CI] & LGB-LR [CI]\n")
    for t in T:
        f.write(f"{t['r']:g} & {t['cheapest']} & {t['cheapest_cost']:.3f} & {t['best_lr'][3:]} & {t['best_lr_cost']:.3f} & "
                f"{t['best_lgb'][4:]} & {t['best_lgb_cost']:.3f} & {t['lgb_alerts_per_1000']:.0f} & {t['lgb_recall']:.3f} & "
                f"{t['ff120_cost']:.3f} & {fmt(t['lgb_minus_ff'])} & {fmt(t['lgb_minus_lr'])} \\\\\n")
pd.DataFrame([{k: (v if not hasattr(v, "diff_per_1000") else round(v.diff_per_1000, 2)) for k, v in t.items()} for t in T]) \
  .round(4).to_csv(f"{OUT}/decision_map_lgb.csv", index=False)

sty = {"R-any": ("#999999", ":", "o"), "R-copy": ("#8172B2", "-.", "o"), "FF-120": ("#C44E52", ":", "o"),
       "LR M1": ("#4C72B0", "-", "o"), "LR M2": ("#DD8452", "--", "o"), "LR M3": ("#55A868", "-", "o"),
       "LGB M2": ("#DD8452", "--", "^"), "LGB M3": ("#55A868", "-", "^")}
fig, ax = plt.subplots(1, 2, figsize=(4.8 * 1.9, 1.9 * 1.9))
for k, (c_, ls, mk) in sty.items():
    ax[0].plot(RATIOS, W[k], ls, color=c_, marker=mk, ms=3, lw=1.3 if k.startswith("LR") or k in RULES else 1.8, label=k,
               alpha=0.55 if k.startswith("LR") else 1)
ax[0].axhline(1, color="gray", lw=1, ls=":"); ax[0].set_xscale("log"); ax[0].set_xticks(RATIOS)
ax[0].set_xticklabels([f"{r:g}" for r in RATIOS], fontsize=7); ax[0].set_ylim(0, 2.3)
ax[0].set_xlabel(r"Cost ratio $r=C_{FN}/C_{FP}$"); ax[0].set_ylabel("Normalized cost"); ax[0].set_title("(a) Expected cost", fontsize=9)
ax[0].legend(fontsize=6, ncol=3, frameon=False)
for k in ["LR M1", "LR M2", "LR M3", "LGB M2", "LGB M3", "Flawfinder"]:
    c_, ls, mk = sty.get(k, ("#C44E52", ":", "o")); d = R[R.config == k]
    ax[1].plot(100 * d.budget, d.recall, ls, color=c_, marker=mk, ms=3, lw=1.8 if k.startswith("LGB") else 1.3, label=k,
               alpha=0.55 if k.startswith("LR") else 1)
ax[1].set_xlabel("Functions reviewed (% of test set)"); ax[1].set_ylabel("Recall"); ax[1].set_title("(b) Review budget", fontsize=9)
ax[1].legend(fontsize=6, ncol=2, frameon=False); [a.grid(alpha=0.25) for a in ax]
fig.tight_layout(); fig.savefig(f"{OUT}/fig_decision.png", dpi=300)
log("done; outputs in", OUT)
print(pd.DataFrame(T)[["r", "cheapest", "cheapest_cost", "best_lr", "best_lr_cost", "best_lgb", "best_lgb_cost", "ff120_cost"]].round(3).to_string(index=False))
