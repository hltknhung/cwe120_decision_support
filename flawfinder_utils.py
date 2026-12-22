"""
Utilities for interpreting Flawfinder CSV output as function-level baselines.
"""

from __future__ import annotations

from io import StringIO

import numpy as np
import pandas as pd


def parse_flawfinder_csv(csv_text: str, function_count: int,
                         cwe_pattern: str = r"CWE-120"):
    """
    Map Flawfinder CSV findings back to function indices.

    The source files should use names containing a numeric function index,
    for example `f000123.c`. Returns arrays for maximum reported level,
    maximum level for the selected CWE, and number of selected-CWE findings.
    """
    if function_count < 0:
        raise ValueError("function_count must be non-negative.")

    max_level = np.zeros(function_count, dtype=np.int16)
    cwe_level = np.zeros(function_count, dtype=np.int16)
    cwe_count = np.zeros(function_count, dtype=np.int32)

    if not csv_text.strip():
        return {
            "max_level": max_level,
            "cwe_level": cwe_level,
            "cwe_count": cwe_count,
        }

    frame = pd.read_csv(StringIO(csv_text))
    required = {"File", "Level", "CWEs"}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"Flawfinder output is missing columns: {sorted(missing)}")

    indices = frame["File"].astype(str).str.extract(r"f(\d+)\.c")[0]
    valid = indices.notna()
    frame = frame.loc[valid].copy()
    indices = indices.loc[valid].astype(int).to_numpy()
    levels = frame["Level"].astype(int).to_numpy()
    is_target = frame["CWEs"].astype(str).str.contains(cwe_pattern, regex=True).to_numpy()

    in_range = (indices >= 0) & (indices < function_count)
    indices, levels, is_target = indices[in_range], levels[in_range], is_target[in_range]

    np.maximum.at(max_level, indices, levels)
    np.maximum.at(cwe_level, indices[is_target], levels[is_target])
    np.add.at(cwe_count, indices[is_target], 1)

    return {
        "max_level": max_level,
        "cwe_level": cwe_level,
        "cwe_count": cwe_count,
    }


def flawfinder_alerts(parsed_findings, minimum_level: int = 1):
    """Create a binary alert vector for the selected CWE and level."""
    if minimum_level < 0:
        raise ValueError("minimum_level must be non-negative.")
    return np.asarray(parsed_findings["cwe_level"]) >= minimum_level


def flawfinder_ranking_score(parsed_findings, count_weight: float = 1e-3):
    """Create a continuous score from finding severity and finding count."""
    if count_weight < 0:
        raise ValueError("count_weight must be non-negative.")
    return (
        np.asarray(parsed_findings["cwe_level"], dtype=float)
        + count_weight * np.asarray(parsed_findings["cwe_count"], dtype=float)
    )
