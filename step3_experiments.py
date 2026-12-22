"""
Step 3 experiments for the KES-IDT paper (reviewer requests). Uses the same data, features and protocol as
experiments_cwe120.py / rq4_experiments.py.

  Part 1  Flawfinder baseline: Flawfinder is run on every test function. FF-120 flags a function when Flawfinder
          reports at least one CWE-120 finding (level >= 1); FF-120-L2 when such a finding has level >= 2.
          Rules are compared with M1-M3; model recall is reported on labelled functions that FF-120 does NOT flag.
  Part 2  M3 trained to convergence (max_iter 5000) versus the reported 300-iteration model.
  Part 3  Vocabulary-seed robustness: M2 and M3 with TF-IDF vocabularies learned on samples drawn with seeds 42, 1, 2.
  Part 4  Non-linear models on all three representations: LightGBM on M1, M2 and M3 (early stopping on validation).
  Part 5  Decision analysis with the Flawfinder rules added (validation-selected cost thresholds, bootstrap CIs)
          and recall/precision over review budgets from 0.5% to 10% (figure).

Every part writes its results to OUT and is skipped on a re-run if they exist (point OUT to Google Drive to keep
them across Colab disconnects).
Run: CSV_PATH=vdisc_clean.csv OUT=results_step3 python step3_experiments.py
"""
import os, sys, json, time, re, glob, shutil, subprocess, gc
import numpy as np, pandas as pd, scipy.sparse as sp
from multiprocessing import Pool
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (average_precision_score, roc_auc_score, precision_recall_curve, precision_score,
                             recall_score, f1_score, matthews_corrcoef)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from experiments_cwe120 import static_metrics, prep, TOK, CODE_COL, TARGET, SEED, K, MIN_DF, NGRAM, RISKY_CALLS

CSV_PATH = os.environ.get("CSV_PATH", "vdisc_clean.csv")
OUT = os.environ.get("OUT", "results_step3"); os.makedirs(OUT, exist_ok=True)
FIT_SAMPLE = int(os.environ.get("FIT_SAMPLE", 100_000))
N_BOOT = int(os.environ.get("N_BOOT", 1000))
SEEDS = [int(s) for s in os.environ.get("VOCAB_SEEDS", "42,1,2").split(",")]
LGB_ROUNDS = int(os.environ.get("LGB_ROUNDS", 1000))
RATIOS = [1, 1.5, 2, 3, 5, 10, 20, 50, 100]
COPY_CALLS = ["strcpy", "strcat", "sprintf", "gets", "memcpy", "memmove", "scanf", "strncpy"]
t0 = time.time()
def log(*a):
    msg = f"[{time.time() - t0:7.0f}s] " + " ".join(str(x) for x in a); print(msg, flush=True)
    open(f"{OUT}/log.txt", "a").write(msg + "\n")
done = lambda f: os.path.exists(f"{OUT}/{f}")

df = pd.read_csv(CSV_PATH, usecols=[CODE_COL, TARGET, "split"])
y = df[TARGET].values.astype(int)
spc = df["split"].astype(str).str.lower()
idx = {"tr": np.where(spc == "train")[0], "va": np.where(spc.isin(["validate", "validation", "val"]))[0],
       "te": np.where(spc == "test")[0]}
ytr, yva, yte = y[idx["tr"]], y[idx["va"]], y[idx["te"]]
yteb = yte.astype(bool); n, P = len(yte), int(yte.sum())
log("sizes", {k: len(v) for k, v in idx.items()})

def f1_thr(s, yy):
    pr, rc, th = precision_recall_curve(yy, s)
    return float(th[np.argmax(2 * pr[:-1] * rc[:-1] / np.maximum(pr[:-1] + rc[:-1], 1e-12))])
def cost_thr(s, yy, r):
    o = np.argsort(-s, kind="stable"); ss, yo = s[o], yy[o].astype(bool)
    tp, fp = np.cumsum(yo), np.cumsum(~yo); last = np.r_[ss[1:] != ss[:-1], True]
    c = fp[last] + r * (yo.sum() - tp[last]); k = int(np.argmin(c))
    return np.inf if r * yo.sum() <= c[k] else ss[last][k]
def metrics(pred, s=None):
    m = dict(precision=precision_score(yte, pred, zero_division=0), recall=recall_score(yte, pred),
             f1=f1_score(yte, pred), mcc=matthews_corrcoef(yte, pred), flagged_pct=100 * pred.mean())
    if s is not None: m.update(roc_auc=roc_auc_score(yte, s), pr_auc=average_precision_score(yte, s))
    return m
brng = np.random.default_rng(SEED + 9); BOOT = [brng.integers(0, n, n) for _ in range(N_BOOT)]
def boot_ci(stat):
    v = np.array([stat(bi) for bi in BOOT]); return np.percentile(v, 2.5), np.percentile(v, 97.5), v

# ================================================================== Part 1: Flawfinder on the test functions
def run_ff(chunk_dir):
    r = subprocess.run(["flawfinder", "--csv", "--minlevel=0", "--quiet", "--dataonly", chunk_dir],
                       capture_output=True, text=True)
    return r.stdout
if not done("flawfinder_test.npz"):
    log("Part 1: running Flawfinder on", len(idx["te"]), "test functions")
    base = "ff_tmp"; shutil.rmtree(base, ignore_errors=True); os.makedirs(base)
    src = df[CODE_COL].values[idx["te"]]; CH = 5000; dirs = []
    for c0 in range(0, len(src), CH):
        d = f"{base}/c{c0 // CH:04d}"; os.makedirs(d); dirs.append(d)
        for j in range(c0, min(c0 + CH, len(src))):
            open(f"{d}/f{j:06d}.c", "w", encoding="utf-8", errors="replace").write(str(src[j]))
    with Pool() as p:
        outs = p.map(run_ff, dirs)
    lv120 = np.zeros(len(src), np.int8); anyhit = np.zeros(len(src), np.int8); n120 = np.zeros(len(src), np.int16)
    names = {}
    for out in outs:
        if not out.strip(): continue
        from io import StringIO
        f = pd.read_csv(StringIO(out))
        j = f["File"].str.extract(r"f(\d+)\.c")[0].astype(int).values
        lev = f["Level"].astype(int).values; is120 = f["CWEs"].astype(str).str.contains("CWE-120").values
        np.maximum.at(anyhit, j, lev)
        np.maximum.at(lv120, j[is120], lev[is120]); np.add.at(n120, j[is120], 1)
        for nm in f.loc[is120, "Name"].astype(str): names[nm] = names.get(nm, 0) + 1
    np.savez_compressed(f"{OUT}/flawfinder_test.npz", lv120=lv120, anyhit=anyhit, n120=n120)
    pd.Series(names).sort_values(ascending=False).to_csv(f"{OUT}/flawfinder_cwe120_rule_counts.csv")
    shutil.rmtree(base, ignore_errors=True); log("Part 1 done; functions with a CWE-120 finding:", int((lv120 > 0).sum()))
ff = np.load(f"{OUT}/flawfinder_test.npz")
FF = {"FF-120": ff["lv120"] >= 1, "FF-120-L2": ff["lv120"] >= 2}
ffscore = ff["lv120"].astype(float) + ff["n120"] / 1000.0          # ranking score for a threshold-free view

# ================================================================== features (same as the original pipeline)
def build_metrics():
    with Pool() as p:
        Mraw = np.array(list(p.imap(static_metrics, df[CODE_COL], chunksize=5000)), dtype=np.float64)
    M = np.clip(StandardScaler().fit(np.log1p(Mraw[idx["tr"]])).transform(np.log1p(Mraw)), -5, 5).astype(np.float32)
    return M, Mraw[:, 10:21]
def build_tfidf(seed):
    rng = np.random.default_rng(seed)
    fit_idx = idx["tr"] if FIT_SAMPLE >= len(idx["tr"]) else rng.choice(idx["tr"], FIT_SAMPLE, replace=False)
    vec = TfidfVectorizer(preprocessor=prep, token_pattern=TOK.pattern, lowercase=False, ngram_range=NGRAM,
                          max_features=K, min_df=MIN_DF, sublinear_tf=True, dtype=np.float32)
    vec.fit(df[CODE_COL].iloc[fit_idx])
    return {k: sp.vstack([vec.transform(df[CODE_COL].iloc[ix[i:i + 100_000]]) for i in range(0, len(ix), 100_000)], format="csr")
            for k, ix in idx.items()}
def fit_lr(X, C, cw, max_iter=300):
    m = LogisticRegression(C=C, class_weight=cw, solver="lbfgs", max_iter=max_iter).fit(X["tr"], ytr)
    return m.decision_function(X["va"]), m.decision_function(X["te"]), int(np.max(m.n_iter_))

need_feats = not all(done(f) for f in ("m3_convergence.csv", "seed_robustness.csv", "lightgbm.csv", "scores_seed42.npz"))
if need_feats:
    M, calls = build_metrics(); log("metrics done")
    X1 = {k: sp.csr_matrix(M[ix]) for k, ix in idx.items()}

# ================================================================== Parts 2 and 3: seeds and convergence
seed_rows = [] if not done("seed_robustness.csv") else None
for seed in SEEDS:
    need42 = seed == 42 and not all(done(f) for f in ("scores_seed42.npz", "m3_convergence.csv", "lightgbm.csv"))
    if seed_rows is None and not need42:
        continue
    X2 = build_tfidf(seed); X3 = {k: sp.hstack([X2[k], X1[k]], format="csr") for k in idx}; log("tf-idf seed", seed, "done")
    s2v, s2t, it2 = fit_lr(X2, 1, "balanced"); s3v, s3t, it3 = fit_lr(X3, 10, None)
    if seed_rows is not None:
        for name, sv, st, it in (("M2", s2v, s2t, it2), ("M3", s3v, s3t, it3)):
            pr = st >= f1_thr(sv, yva)
            seed_rows.append(dict(seed=seed, config=name, iterations=it, pr_auc=average_precision_score(yte, st), f1=f1_score(yte, pr)))
        log("seed", seed, seed_rows[-2:])
    if seed == 42 and need42:
        s1v, s1t, _ = fit_lr(X1, 10, None)
        np.savez_compressed(f"{OUT}/scores_seed42.npz", **{"M1_va": s1v, "M1_te": s1t, "M2_va": s2v, "M2_te": s2t,
                                                          "M3_va": s3v, "M3_te": s3t},
                            calls_te=np.minimum(calls[idx["te"]], 255).astype(np.uint8))
        if not done("m3_convergence.csv"):
            c_v, c_t, it_c = fit_lr(X3, 10, None, max_iter=5000)
            rows = []
            for name, sv, st, it in (("M3, 300 iterations", s3v, s3t, it3), ("M3, converged", c_v, c_t, it_c)):
                pr = st >= f1_thr(sv, yva); f1lo, f1hi, _ = boot_ci(lambda b: f1_score(yte[b], pr[b]))
                aplo, aphi, _ = boot_ci(lambda b: average_precision_score(yte[b], st[b]))
                rows.append(dict(config=name, iterations=it, **metrics(pr, st), f1_lo=f1lo, f1_hi=f1hi, pr_lo=aplo, pr_hi=aphi))
            # converged M3 versus M2 (the comparison the reviewer asked about)
            pr2, prc = s2t >= f1_thr(s2v, yva), c_t >= f1_thr(c_v, yva)
            lo, hi, v = boot_ci(lambda b: average_precision_score(yte[b], c_t[b]) - average_precision_score(yte[b], s2t[b]))
            rows.append(dict(config="converged M3 minus M2 (PR-AUC)", pr_auc=v.mean(), pr_lo=lo, pr_hi=hi,
                             p=min(1.0, 2 * min((v <= 0).mean(), (v >= 0).mean()))))
            lo, hi, v = boot_ci(lambda b: f1_score(yte[b], prc[b]) - f1_score(yte[b], pr2[b]))
            rows.append(dict(config="converged M3 minus M2 (F1)", f1=v.mean(), f1_lo=lo, f1_hi=hi,
                             p=min(1.0, 2 * min((v <= 0).mean(), (v >= 0).mean()))))
            pd.DataFrame(rows).round(4).to_csv(f"{OUT}/m3_convergence.csv", index=False); log("Part 2 done", rows[:2])
        if not done("lightgbm.csv"):
            import lightgbm as lgb
            rows, lgbs = [], {}
            for name, X in (("M1", X1), ("M2", X2), ("M3", X3)):
                clf = lgb.LGBMClassifier(n_estimators=LGB_ROUNDS, learning_rate=0.1, num_leaves=63, min_child_samples=50,
                                         colsample_bytree=0.5, max_bin=63, random_state=SEED, n_jobs=-1, verbose=-1)
                clf.fit(X["tr"].astype(np.float32), ytr, eval_set=[(X["va"].astype(np.float32), yva)], eval_metric="average_precision",
                        callbacks=[lgb.early_stopping(50, verbose=False)])
                sv, st = clf.predict_proba(X["va"])[:, 1], clf.predict_proba(X["te"])[:, 1]; lgbs[name] = st
                pr = st >= f1_thr(sv, yva); f1lo, f1hi, _ = boot_ci(lambda b: f1_score(yte[b], pr[b]))
                aplo, aphi, _ = boot_ci(lambda b: average_precision_score(yte[b], st[b]))
                rows.append(dict(config=f"{name}, LightGBM", rounds=int(clf.best_iteration_ or LGB_ROUNDS), threshold=f1_thr(sv, yva),
                                 **metrics(pr, st), f1_lo=f1lo, f1_hi=f1hi, pr_lo=aplo, pr_hi=aphi))
                log(name, "LightGBM done", rows[-1]["pr_auc"])
            for a, b in (("M2", "M1"), ("M3", "M2")):
                lo, hi, v = boot_ci(lambda bi: average_precision_score(yte[bi], lgbs[a][bi]) - average_precision_score(yte[bi], lgbs[b][bi]))
                rows.append(dict(config=f"LightGBM {a} minus {b} (PR-AUC)", pr_auc=v.mean(), pr_lo=lo, pr_hi=hi,
                                 p=min(1.0, 2 * min((v <= 0).mean(), (v >= 0).mean()))))
            pd.DataFrame(rows).round(4).to_csv(f"{OUT}/lightgbm.csv", index=False); log("Part 4 done")
    del X2, X3; gc.collect()
if seed_rows is not None:
    sr = pd.DataFrame(seed_rows); sr.round(4).to_csv(f"{OUT}/seed_robustness.csv", index=False)
    sr.groupby("config")[["pr_auc", "f1"]].agg(["mean", "std", "min", "max"]).round(4).to_csv(f"{OUT}/seed_robustness_summary.csv")
    log("Part 3 done")

# ================================================================== Part 5: decision analysis with Flawfinder
Z = np.load(f"{OUT}/scores_seed42.npz"); S = {c: (Z[f"{c}_va"], Z[f"{c}_te"]) for c in ("M1", "M2", "M3")}
has = Z["calls_te"] > 0; col = {f: i for i, f in enumerate(RISKY_CALLS)}
RULES = {"R-any": has.any(axis=1), "R-copy": has[:, [col[f] for f in COPY_CALLS]].any(axis=1), **FF}
f1t = {c: f1_thr(S[c][0], yva) for c in S}
A = [dict(policy=k, **metrics(v)) for k, v in RULES.items()]
A += [dict(policy=c, **metrics(S[c][1] >= f1t[c], S[c][1])) for c in S]
A.append(dict(policy="Flawfinder score (ranking)", pr_auc=average_precision_score(yte, ffscore), roc_auc=roc_auc_score(yte, ffscore)))
A = pd.DataFrame(A).set_index("policy"); A.round(4).to_csv(f"{OUT}/rules_vs_models.csv")
# labelled functions that Flawfinder does not flag
for rule in ("FF-120", "R-copy"):
    miss = ~RULES[rule]
    st = pd.DataFrame([dict(stratum=f"not flagged by {rule}", config=c, functions=int(miss.sum()), positives=int(yteb[miss].sum()),
                            recall=(S[c][1][miss] >= f1t[c])[yteb[miss]].mean(),
                            pr_auc=average_precision_score(yte[miss], S[c][1][miss])) for c in S])
    st.round(4).to_csv(f"{OUT}/strata_not_{rule}.csv", index=False)
ffpos = (RULES["FF-120"] & yteb).sum() / max(yteb.sum(), 1)
log("share of labelled test functions flagged by FF-120:", round(ffpos, 4))

# cost analysis
B, D = [], []
for r in RATIOS:
    pred = {"No alert": np.zeros(n, bool), "Flag all": np.ones(n, bool), **RULES}
    for c in S: pred[c] = S[c][1] >= cost_thr(S[c][0], yva, r)
    cv = {k: (v & ~yteb).astype(np.float32) + r * (~v & yteb).astype(np.float32) for k, v in pred.items()}
    triv = min(r * P, n - P)
    for k, v in pred.items():
        tp = int((v & yteb).sum()); fp = int((v & ~yteb).sum())
        B.append(dict(r=r, policy=k, recall=tp / P, precision=tp / max(tp + fp, 1), alerts_per_1000=1000 * v.mean(),
                      cost_per_1000=1000 * cv[k].sum() / n, norm_cost=cv[k].sum() / triv))
    bm = min(S, key=lambda c: cv[c].sum()); br = min(RULES, key=lambda c: cv[c].sum())
    for a, b in ((bm, br), (bm, "FF-120")):
        d = cv[a] - cv[b]; lo, hi, v = boot_ci(lambda bi: d[bi].mean() * 1000)
        D.append(dict(r=r, comparison=f"{a} - {b}", diff_per_1000=d.mean() * 1000, lo=lo, hi=hi,
                      p=min(1.0, 2 * min((v <= 0).mean(), (v >= 0).mean()))))
B = pd.DataFrame(B); B.round(4).to_csv(f"{OUT}/costs_with_flawfinder.csv", index=False)
pd.DataFrame(D).round(4).to_csv(f"{OUT}/cost_differences_with_flawfinder.csv", index=False)

# review budgets 0.5%..10%
budgets = [0.005, 0.01, 0.02, 0.03, 0.05, 0.075, 0.10]
R = []
for c in S:
    o = np.argsort(-S[c][1], kind="stable")
    for b_ in budgets:
        k = int(round(b_ * n)); tp = yteb[o[:k]].sum(); R.append(dict(config=c, budget=b_, recall=tp / P, precision=tp / k))
o = np.argsort(-ffscore, kind="stable")
for b_ in budgets:
    k = int(round(b_ * n)); tp = yteb[o[:k]].sum(); R.append(dict(config="Flawfinder", budget=b_, recall=tp / P, precision=tp / k))
R = pd.DataFrame(R); R.round(4).to_csv(f"{OUT}/review_budgets.csv", index=False)

fig, ax = plt.subplots(1, 2, figsize=(9, 3.0))
sty = {"No alert": None, "Flag all": None, "R-any": ("#999999", ":"), "R-copy": ("#8172B2", "-."), "FF-120": ("#C44E52", ":"),
       "FF-120-L2": None, "M1": ("#4C72B0", "-"), "M2": ("#DD8452", "--"), "M3": ("#55A868", "-")}
for k, s_ in sty.items():
    if s_ is None: continue
    d = B[B.policy == k]; ax[0].plot(d.r, d.norm_cost, s_[1], color=s_[0], marker="o", ms=2.5, lw=1.4, label=k)
ax[0].axhline(1, color="gray", lw=1, ls=":"); ax[0].set_xscale("log"); ax[0].set_xticks(RATIOS); ax[0].set_xticklabels([f"{r:g}" for r in RATIOS], fontsize=7)
ax[0].set_ylim(0, 2.2); ax[0].set_xlabel(r"Cost ratio $r=C_{FN}/C_{FP}$"); ax[0].set_ylabel("Normalised cost"); ax[0].set_title("(a) Expected cost", fontsize=9)
ax[0].legend(fontsize=6.5, ncol=2, frameon=False)
for c, s_ in (("M1", ("#4C72B0", "-")), ("M2", ("#DD8452", "--")), ("M3", ("#55A868", "-")), ("Flawfinder", ("#C44E52", ":"))):
    d = R[R.config == c]; ax[1].plot(100 * d.budget, d.recall, s_[1], color=s_[0], marker="o", ms=2.5, lw=1.4, label=c)
ax[1].set_xlabel("Functions reviewed (% of test set)"); ax[1].set_ylabel("Recall"); ax[1].set_title("(b) Recall within a review budget", fontsize=9)
ax[1].legend(fontsize=6.5, frameon=False); [a.grid(alpha=0.25) for a in ax]; fig.tight_layout(); fig.savefig(f"{OUT}/fig_decision.png", dpi=300)
log("Part 5 done"); print(A.round(3).to_string())
