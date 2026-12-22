"""
Near-duplicate analysis between training and validation/test functions (Draper VDISC).

Three levels of similarity between a test/validation function and ANY training function:
  T1  identical after removing comments and collapsing whitespace            (type-1 clones)
  T2  identical after also abstracting identifiers and literals              (type-2 clones)
  NEAR estimated Jaccard similarity >= JACC between the sets of 3-token shingles of the
        abstracted token stream (MinHash, 60 permutations, LSH with 12 bands x 5 rows)

Part A (full partitions): needs DATA_DIR with files__2_.zip (or VDISC_train_parte*.csv), VDISC_validate.csv, VDISC_test.csv
        -> results/near_dup_full.csv
Part B (experiment data): needs CSV_PATH (vdisc_clean.csv, as used by experiments_cwe120.py)
        -> results/near_dup_sample.csv, results/near_dup_flags_test.npz (flag per test function, in the row order of the CSV)
        With the full official partitions in CSV_PATH (CSV_IS_FULL=1, default) it also writes results/near_dup_full.csv,
        so part A is optional.

Run: python near_duplicates.py      (env: DATA_DIR, CSV_PATH, JACC=0.8, PART=A,B)
"""
import os, re, glob, zipfile, hashlib, time, sys
import numpy as np, pandas as pd

DATA_DIR = os.environ.get("DATA_DIR", ".")
CSV_PATH = os.environ.get("CSV_PATH", "vdisc_clean.csv")
JACC = float(os.environ.get("JACC", 0.8))
PARTS = os.environ.get("PART", "A,B").split(",")
SEED, NPERM, BANDS, ROWS = 42, 60, 12, 5
MAXCAND = 8                                    # candidates examined per (query, band)
os.makedirs("results", exist_ok=True)

COMMENT_RE = re.compile(r"//[^\n]*|/\*.*?\*/", re.S)
STR_RE = re.compile(r'"(?:\\.|[^"\\\n])*"')
TOK = re.compile(r"[A-Za-z_]\w*|\d[\w.]*|==|!=|<=|>=|&&|\|\||->|\+\+|--|<<|>>|[^\s\w]")
KEYWORDS = set("""auto break case char const continue default do double else enum extern float for goto if inline int long
register return short signed sizeof static struct switch typedef union unsigned void volatile while class namespace new delete
try catch throw template typename public private protected virtual bool true false nullptr""".split())
SYM = {}                                       # token -> small integer id (shared by all documents)
def sid(t):
    v = SYM.get(t)
    if v is None:
        v = SYM[t] = len(SYM) + 1
    return v
ID, NUM = sid("<ID>"), sid("<NUM>")
rng = np.random.default_rng(SEED)
A = rng.integers(1, 2**61 - 1, NPERM, dtype=np.uint64) | np.uint64(1)
B = rng.integers(0, 2**61 - 1, NPERM, dtype=np.uint64)
P = np.uint64(1_000_003)

def h64(b):
    return int.from_bytes(hashlib.blake2b(b, digest_size=8).digest(), "little")

def describe(src):
    """returns (t1_hash, t2_hash, minhash signature uint32[NPERM], n_shingles)"""
    nc = COMMENT_RE.sub(" ", src)
    t1 = h64(" ".join(STR_RE.sub('""', nc).split()).encode())
    toks = TOK.findall(STR_RE.sub(" ", nc))
    ids = np.fromiter((NUM if t[0].isdigit() else (sid(t) if (t in KEYWORDS or not (t[0].isalpha() or t[0] == "_")) else ID)
                       for t in toks), dtype=np.uint64, count=len(toks))
    t2 = h64(ids.tobytes())
    if len(ids) < 3:
        sh = ids if len(ids) else np.zeros(1, dtype=np.uint64)
    else:
        sh = (ids[:-2] * P + ids[1:-1]) * P + ids[2:]
    sh = np.unique(sh)
    sig = ((sh[None, :] * A[:, None] + B[:, None]) >> np.uint64(32)).min(axis=1).astype(np.uint32)
    return t1, t2, sig

def describe_many(texts, label=""):
    n = len(texts); T1 = np.empty(n, np.uint64); T2 = np.empty(n, np.uint64); S = np.empty((n, NPERM), np.uint32)
    t0 = time.time()
    for i, s in enumerate(texts):
        T1[i], T2[i], S[i] = describe(s)
        if (i + 1) % 100_000 == 0:
            print(f"  {label}: {i + 1}/{n} ({time.time() - t0:.0f}s)", flush=True)
    return T1, T2, S

def band_keys(S):
    out = []
    for b in range(BANDS):
        blk = S[:, b * ROWS:(b + 1) * ROWS].astype(np.uint64)
        k = np.zeros(len(S), np.uint64)
        for j in range(ROWS):
            k = k * np.uint64(0x9E3779B97F4A7C15) + blk[:, j] + np.uint64(j)
        out.append(k)
    return out

class TrainIndex:
    def __init__(self, T1, T2, S, y):
        self.t1, self.t2, self.S, self.y = np.sort(np.unique(T1)), np.sort(np.unique(T2)), S, y
        self.t2all = T2; self.o2 = np.argsort(T2, kind="stable"); self.t2sorted = T2[self.o2]
        self.bands = []
        for k in band_keys(S):
            o = np.argsort(k, kind="stable"); self.bands.append((k[o], o))
    def query(self, T1, T2, S, y=None):
        n = len(T1)
        f1 = np.isin(T1, self.t1); f2 = np.isin(T2, self.t2)
        best = np.zeros(n); lab = np.full(n, -1, np.int8)
        for (ks, o), qk in zip(self.bands, band_keys(S)):
            lo = np.searchsorted(ks, qk, "left"); hi = np.searchsorted(ks, qk, "right")
            has = np.where(hi > lo)[0]
            for c in range(MAXCAND):
                m = has[(hi[has] - lo[has]) > c]
                if len(m) == 0:
                    break
                cand = o[lo[m] + c]
                est = (S[m] == self.S[cand]).mean(axis=1)
                upd = est > best[m]
                best[m[upd]] = est[upd]; lab[m[upd]] = self.y[cand[upd]]
        near = best >= JACC
        # type-1/2 clones are also near-duplicates by definition
        near |= f2 | f1
        best = np.where(f2 | f1, 1.0, best)
        return f1, f2, near, best, lab

def read_full():
    parts = sorted(glob.glob(os.path.join(DATA_DIR, "VDISC_train_parte*.csv")))
    def gen_train():
        if parts:
            for p in parts:
                yield pd.read_csv(p)
        else:
            z = zipfile.ZipFile(glob.glob(os.path.join(DATA_DIR, "*.zip"))[0])
            for n in sorted(x for x in z.namelist() if "VDISC_train_parte" in x):
                with z.open(n) as fh:
                    yield pd.read_csv(fh)
    return gen_train

def cached_describe(name, loader, t_start, budget):
    """fingerprints of one source file, cached on disk so an interrupted run resumes (budget: seconds per call, 0 = unlimited)"""
    f = f"results/nd_cache/{name}.npz"
    if os.path.exists(f):
        z = np.load(f); return z["t1"], z["t2"], z["S"], z["y"]
    if budget and time.time() - t_start > budget:
        print(f"time budget reached before '{name}': run the script again to continue", flush=True); sys.exit(0)
    d = loader()
    t1, t2, S = describe_many(d["functionSource"].tolist(), name)
    y = d["CWE-120"].values.astype(np.int8)
    os.makedirs("results/nd_cache", exist_ok=True)
    np.savez(f, t1=t1, t2=t2, S=S, y=y)
    return t1, t2, S, y

def part_A():
    print("== Part A: full partitions", flush=True)
    t0 = time.time(); budget = float(os.environ.get("BUDGET", 0))
    parts = sorted(glob.glob(os.path.join(DATA_DIR, "VDISC_train_parte*.csv")))
    names = []
    if parts:
        loaders = {f"train_{i + 1:02d}": (lambda p=p: pd.read_csv(p)) for i, p in enumerate(parts)}
    else:
        zp = glob.glob(os.path.join(DATA_DIR, "*.zip"))[0]
        members = sorted(x for x in zipfile.ZipFile(zp).namelist() if "VDISC_train_parte" in x)
        def mk(m):
            def ld():
                with zipfile.ZipFile(zp).open(m) as fh:
                    return pd.read_csv(fh)
            return ld
        loaders = {f"train_{i + 1:02d}": mk(m) for i, m in enumerate(members)}
    loaders["validate"] = lambda: pd.read_csv(os.path.join(DATA_DIR, "VDISC_validate.csv"))
    loaders["test"] = lambda: pd.read_csv(os.path.join(DATA_DIR, "VDISC_test.csv"))
    fp = {n: cached_describe(n, l, t0, budget) for n, l in loaders.items()}
    tn = [n for n in fp if n.startswith("train_")]
    T1 = np.concatenate([fp[n][0] for n in tn]); T2 = np.concatenate([fp[n][1] for n in tn])
    S = np.vstack([fp[n][2] for n in tn]); y = np.concatenate([fp[n][3] for n in tn])
    print("train fingerprints loaded", len(T1), round(time.time() - t0), "s", flush=True)
    idx = TrainIndex(T1, T2, S, y)
    rows = [dict(partition="train", n=len(T1), t1_dup_within=int(len(T1) - len(np.unique(T1))), t2_dup_within=int(len(T1) - len(np.unique(T2))))]
    for part in ("validate", "test"):
        q1, q2, qS, yq = fp[part]
        f1, f2, near, best, lab = idx.query(q1, q2, qS)
        yq = yq.astype(int); pos = yq == 1
        r = dict(partition=part, n=len(yq), positives=int(pos.sum()),
                 t1_in_train=int(f1.sum()), t2_in_train=int(f2.sum()), near_in_train=int(near.sum()),
                 near_pct=round(100 * near.mean(), 2), t2_pct=round(100 * f2.mean(), 2),
                 near90_pct=round(100 * (best >= 0.9).mean(), 2), near70_pct=round(100 * (best >= 0.7).mean(), 2),
                 near_pos=int((near & pos).sum()), near_pos_pct_of_pos=round(100 * (near & pos).sum() / max(pos.sum(), 1), 2),
                 prev_in_near=round(float(yq[near].mean()) if near.any() else float("nan"), 4),
                 prev_in_rest=round(float(yq[~near].mean()), 4),
                 pos_best_match_is_pos_pct=round(100 * float((lab[near & pos & (lab >= 0)] == 1).mean()), 1) if (near & pos & (lab >= 0)).any() else float("nan"),
                 label_agreement_near=round(float((lab[near & (lab >= 0)] == yq[near & (lab >= 0)]).mean()), 4) if (near & (lab >= 0)).any() else float("nan"))
        rows.append(r); print(r, flush=True)
    pd.DataFrame(rows).to_csv("results/near_dup_full.csv", index=False)
    print("Part A done", round(time.time() - t0), "s", flush=True)

def part_B():
    print("== Part B: experiment sample", flush=True)
    t0 = time.time()
    d = pd.read_csv(CSV_PATH, usecols=["functionSource", "CWE-120", "split"])
    tr = d[d.split == "train"]; te = d[d.split == "test"]; va = d[d.split == "validate"]
    t1, t2, S = describe_many(tr["functionSource"].tolist(), "sample train")
    idx = TrainIndex(t1, t2, S, tr["CWE-120"].values.astype(np.int8))
    rows, flags = [], {}
    for name, q in (("validate", va), ("test", te)):
        q1, q2, qS = describe_many(q["functionSource"].tolist(), f"sample {name}")
        f1, f2, near, best, lab = idx.query(q1, q2, qS)
        yq = q["CWE-120"].values.astype(int)
        pos = yq == 1
        rows.append(dict(partition=name, n=len(q), t1_in_train_sample=int(f1.sum()), t2_in_train_sample=int(f2.sum()),
                         near_in_train_sample=int(near.sum()), near_pct=round(100 * near.mean(), 2),
                         near90_pct=round(100 * (best >= 0.9).mean(), 2), t2_pct=round(100 * f2.mean(), 2),
                         near_pos=int((near & pos).sum()), positives=int(yq.sum()),
                         # same fields as part A, so that part B on the full CSV can stand in for part A
                         t1_in_train=int(f1.sum()), t2_in_train=int(f2.sum()), near_in_train=int(near.sum()),
                         near_pos_pct_of_pos=round(100 * (near & pos).sum() / max(pos.sum(), 1), 2),
                         pos_best_match_is_pos_pct=round(100 * float((lab[near & pos & (lab >= 0)] == 1).mean()), 1)
                         if (near & pos & (lab >= 0)).any() else float("nan")))
        flags[name] = near; flags[name + "_best"] = best
    pd.DataFrame(rows).to_csv("results/near_dup_sample.csv", index=False)
    if os.environ.get("CSV_IS_FULL", "1") == "1" and not os.path.exists("results/near_dup_full.csv"):
        # vdisc_clean.csv built from the official files holds the complete partitions: part B is then the
        # full-partition analysis, and part A (which needs the original CSV release) is not required.
        pd.DataFrame(rows).to_csv("results/near_dup_full.csv", index=False)
    np.savez("results/near_dup_flags_test.npz", test=flags["test"], test_best=flags["test_best"], jacc=JACC)
    print(pd.DataFrame(rows).to_string(), "\nPart B done", round(time.time() - t0), "s", flush=True)

if __name__ == "__main__":
    if "B" in PARTS:
        part_B()
    if "A" in PARTS:
        part_A()