"""
Builds vdisc_clean.csv directly from the official Draper VDISC HDF5 files
(VDISC_train.hdf5, VDISC_validate.hdf5, VDISC_test.hdf5; https://osf.io/d45bw/),
with the same columns, row order (train, validate, test) and cleaning as build_dataset.py.
Run: DATA_DIR=folder_with_hdf5 CSV_PATH=vdisc_clean.csv python build_from_hdf5.py
"""
import os, glob
import h5py, numpy as np, pandas as pd

DATA_DIR = os.environ.get("DATA_DIR", ".")
OUT = os.environ.get("CSV_PATH", "vdisc_clean.csv")
LAB = ["CWE-119", "CWE-120", "CWE-469", "CWE-476", "CWE-other"]

def find(part):
    c = [f for f in glob.glob(os.path.join(DATA_DIR, "**", "*.hdf5"), recursive=True) + glob.glob(os.path.join(DATA_DIR, "**", "*.h5"), recursive=True)
         if part in os.path.basename(f).lower()]
    if not c:
        raise FileNotFoundError(f"no HDF5 file containing '{part}' under {DATA_DIR}")
    return c[0]

parts = []
for split, key in (("train", "train"), ("validate", "valid"), ("test", "test")):
    with h5py.File(find(key), "r") as h:
        src = [s.decode("utf-8", "replace") if isinstance(s, bytes) else str(s) for s in h["functionSource"][:]]
        d = pd.DataFrame({"functionSource": src})
        for l in LAB:
            d[l] = np.asarray(h[l][:]).astype(int)
    d["split"] = split
    parts.append(d); print(split, d.shape, "CWE-120 rate", round(d["CWE-120"].mean(), 4))
df = pd.concat(parts, ignore_index=True)
df = df[df["functionSource"].astype(str).str.strip().str.len() > 0].copy()
df["code_len"] = df["functionSource"].str.len()
df = df[["functionSource"] + LAB + ["split", "code_len"]]
print(df["split"].value_counts()); df.to_csv(OUT, index=False); print("saved", OUT, df.shape)
