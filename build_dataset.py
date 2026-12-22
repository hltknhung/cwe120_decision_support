"""
Builds vdisc_clean.csv from the original Draper VDISC files (same steps as the cleaning notebook):
concatenate train parts + validate + test, add `split`, drop empty functions, labels -> int, add code_len.
Input  : DATA_DIR containing VDISC_validate.csv, VDISC_test.csv and either VDISC_train_parte*.csv or a .zip with them
Output : CSV_PATH (default vdisc_clean.csv)
"""
import os, glob, zipfile
import pandas as pd

DATA_DIR = os.environ.get("DATA_DIR", ".")
OUT = os.environ.get("CSV_PATH", "vdisc_clean.csv")
SMOKE = os.environ.get("SMOKE") == "1"          # tiny subset, only to test the code
LAB = ["CWE-119", "CWE-120", "CWE-469", "CWE-476", "CWE-other"]

def read_train():
    parts = sorted(glob.glob(os.path.join(DATA_DIR, "VDISC_train_parte*.csv")))
    if parts:
        return [pd.read_csv(p) for p in (parts[:1] if SMOKE else parts)]
    dfs = []
    for zp in glob.glob(os.path.join(DATA_DIR, "*.zip")):
        z = zipfile.ZipFile(zp)
        names = sorted(n for n in z.namelist() if "VDISC_train_parte" in n)
        for n in (names[:1] if SMOKE else names):
            with z.open(n) as f:
                dfs.append(pd.read_csv(f))
    if not dfs:
        raise FileNotFoundError("No VDISC_train_parte*.csv (or zip containing them) in " + DATA_DIR)
    return dfs

n = 30000 if SMOKE else None
parts = {"train": pd.concat(read_train(), ignore_index=True),
         "validate": pd.read_csv(os.path.join(DATA_DIR, "VDISC_validate.csv"), nrows=n),
         "test": pd.read_csv(os.path.join(DATA_DIR, "VDISC_test.csv"), nrows=n)}
for k, d in parts.items():
    d["split"] = k
df = pd.concat(parts.values(), ignore_index=True)
print("loaded:", df.shape)
df = df[df["functionSource"].astype(str).str.strip().str.len() > 0].copy()
df[LAB] = df[LAB].astype(int)
df["code_len"] = df["functionSource"].str.len()
df = df[["functionSource"] + LAB + ["split", "code_len"]]
print(df["split"].value_counts())
print(df.groupby("split")["CWE-120"].agg(["sum", "mean"]))
df.to_csv(OUT, index=False)
print("saved", OUT, df.shape)
