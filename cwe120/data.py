"""Draper VDISC: preparation of the function table and access to the official partitions."""
import glob
import os

import numpy as np
import pandas as pd

from .config import CODE_COLUMN, LABELS, TARGET


def _find_hdf5(data_dir, part):
    files = (glob.glob(os.path.join(data_dir, "**", "*.hdf5"), recursive=True)
             + glob.glob(os.path.join(data_dir, "**", "*.h5"), recursive=True))
    matches = [f for f in files if part in os.path.basename(f).lower()]
    if not matches:
        raise FileNotFoundError(f"No Draper VDISC HDF5 file for '{part}' under {data_dir}")
    return matches[0]


def build_function_table(data_dir, csv_path):
    """Combine the official HDF5 partitions (train, validate, test) into one CSV file."""
    import h5py

    parts = []
    for split, key in (("train", "train"), ("validate", "valid"), ("test", "test")):
        with h5py.File(_find_hdf5(data_dir, key), "r") as h:
            source = [s.decode("utf-8", "replace") if isinstance(s, bytes) else str(s)
                      for s in h[CODE_COLUMN][:]]
            part = pd.DataFrame({CODE_COLUMN: source})
            for label in LABELS:
                part[label] = np.asarray(h[label][:]).astype(int)
        part["split"] = split
        parts.append(part)
    table = pd.concat(parts, ignore_index=True)
    table = table[table[CODE_COLUMN].astype(str).str.strip().str.len() > 0]
    table[[CODE_COLUMN] + LABELS + ["split"]].to_csv(csv_path, index=False)
    return csv_path


class Partitions:
    """Source code, CWE-120 labels and row indices of the training, validation and test partitions."""

    def __init__(self, csv_path):
        table = pd.read_csv(csv_path, usecols=[CODE_COLUMN, TARGET, "split"])
        split = table["split"].astype(str).str.lower()
        self.source = table[CODE_COLUMN].astype(str)
        self.y = table[TARGET].values.astype(int)
        self.index = {"train": np.where(split == "train")[0],
                      "validation": np.where(split.isin(["validate", "validation", "val"]))[0],
                      "test": np.where(split == "test")[0]}

    def labels(self, part):
        return self.y[self.index[part]]

    def code(self, part):
        return self.source.iloc[self.index[part]]
