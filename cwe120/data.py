"""Draper VDISC: preparation of the function table and access to the official partitions."""
import glob
import os

import numpy as np
import pandas as pd

from .config import CODE_COLUMN, LABELS, TARGET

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
