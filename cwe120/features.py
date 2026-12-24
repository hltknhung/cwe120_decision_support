"""Function representations: static metrics (M1, M1s), token N-grams (M2) and their combination (M3)."""
import re
from multiprocessing import Pool

import numpy as np
import scipy.sparse as sp
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler

from .config import (API_CALLS, MIN_DOCUMENT_FREQUENCY, N_STRUCTURAL, NGRAM_RANGE,
                     VOCABULARY_SAMPLE, VOCABULARY_SIZE)

def static_metrics(code):
    """Ten structural metrics followed by the counts of the eleven API calls."""
    lines = code.split("\n")
    non_empty = [line for line in lines if line.strip()]
    comments = sum(1 for line in non_empty if line.strip().startswith(("//", "/*", "*")))
    tokens = TOKEN.findall(code)
    cyclomatic = 1 + sum(code.count(k) if not k.isalpha() else len(re.findall(rf"\b{k}\b", code))
                         for k in _BRANCHES)
    depth = max_depth = 0
    for ch in code:
        if ch == "{":
            depth += 1
            max_depth = max(max_depth, depth)
        elif ch == "}":
            depth = max(depth - 1, 0)
    values = [len(lines), len(non_empty), comments, len(tokens), cyclomatic, max_depth, code.count("*"),
              code.count("["), len(re.findall(r"\b\w+\s*\(", code)),
              float(np.mean([len(line) for line in non_empty])) if non_empty else 0.0]
    values += [len(re.findall(rf"\b{f}\s*\(", code)) for f in API_CALLS]
    return values


def raw_metrics(source):
    """Unscaled metric matrix for a sequence of functions (one row per function)."""
    with Pool() as pool:
        return np.array(list(pool.imap(static_metrics, source, chunksize=5000)), dtype=np.float64)


def scale_metrics(raw, train_index):
    """log(1 + x), standardization with training statistics and clipping to [-5, 5]."""
    logged = np.log1p(raw)
    scaler = StandardScaler().fit(logged[train_index])
    return np.clip(scaler.transform(logged), -5, 5).astype(np.float32)


def metric_representations(scaled, index):
    """M1 (21 metrics) and M1s (10 structural metrics) for each partition, as sparse matrices."""
    m1 = {part: sp.csr_matrix(scaled[ix]) for part, ix in index.items()}
    m1s = {part: sp.csr_matrix(scaled[ix][:, :N_STRUCTURAL]) for part, ix in index.items()}
    return m1, m1s


def remove_comments_and_strings(code):
    return _STRING.sub(" ", _COMMENT.sub(" ", code))


def combined_representation(m2, m1):
    """M3: N-grams followed by the 21 metrics."""
    return {part: sp.hstack([m2[part], m1[part]], format="csr") for part in m2}
