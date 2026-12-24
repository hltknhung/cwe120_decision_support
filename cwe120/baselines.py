"""Rule-based baselines: API-call presence rules and Flawfinder (FF-120)."""
import os
import shutil
import subprocess
import tempfile
from io import StringIO
from multiprocessing import Pool

import numpy as np
import pandas as pd

from .config import API_CALLS, COPY_CALLS, N_STRUCTURAL


def api_rules(raw_metrics):
    """R-any: a call to any of the eleven APIs; R-copy: a call to one of the eight buffer-writing APIs."""
    calls = raw_metrics[:, N_STRUCTURAL:N_STRUCTURAL + len(API_CALLS)] > 0
    column = {name: i for i, name in enumerate(API_CALLS)}
    return {"R-any": calls.any(axis=1), "R-copy": calls[:, [column[c] for c in COPY_CALLS]].any(axis=1)}


def _flawfinder_csv(directory):
    run = subprocess.run(["flawfinder", "--csv", "--minlevel=0", "--quiet", "--dataonly", directory],
                         capture_output=True, text=True)
    return run.stdout


def flawfinder_findings(source, chunk=5000):
    """Highest CWE-120 risk level and number of CWE-120 findings per function (Flawfinder 2.0.20)."""
    source = list(source)
    level = np.zeros(len(source), np.int8)
    count = np.zeros(len(source), np.int16)
    workdir = tempfile.mkdtemp(prefix="flawfinder_")
    try:
        directories = []
        for start in range(0, len(source), chunk):
            directory = os.path.join(workdir, f"c{start // chunk:05d}")
            os.makedirs(directory)
            directories.append(directory)
            for j in range(start, min(start + chunk, len(source))):
                with open(os.path.join(directory, f"f{j:07d}.c"), "w", encoding="utf-8", errors="replace") as fh:
                    fh.write(source[j])
        with Pool() as pool:
            outputs = pool.map(_flawfinder_csv, directories)
    finally:
        shutil.rmtree(workdir, ignore_errors=True)
    for output in outputs:
        if not output.strip():
            continue
        findings = pd.read_csv(StringIO(output))
        function = findings["File"].str.extract(r"f(\d+)\.c")[0].astype(int).values
        risk = findings["Level"].astype(int).values
        cwe120 = findings["CWEs"].astype(str).str.contains("CWE-120").values
        np.maximum.at(level, function[cwe120], risk[cwe120])
        np.add.at(count, function[cwe120], 1)
    return level, count


def ff120(level, count):
    """FF-120 alerts (a CWE-120 finding at risk level >= 1) and a ranking score:
    highest CWE-120 risk level, ties broken by the number of such findings."""
    return level >= 1, level.astype(float) + np.minimum(count, 999) / 1000.0
