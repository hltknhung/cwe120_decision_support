import hashlib
import re

import numpy as np

from .config import MINHASH_PERMUTATIONS, NEAR_DUPLICATE_JACCARD, SEED

class _Fingerprinter:
    
def near_duplicate_flags(train_source, test_source, threshold=NEAR_DUPLICATE_JACCARD):
    """True for each test function whose estimated Jaccard similarity to some training function is >= threshold."""
    fingerprint = _Fingerprinter()
    train_exact, train_sig = fingerprint.many(train_source)
    test_exact, test_sig = fingerprint.many(test_source)
    best = np.zeros(len(test_exact))
    for train_key, test_key in zip(_band_keys(train_sig), _band_keys(test_sig)):
        order = np.argsort(train_key, kind="stable")
        sorted_key = train_key[order]
        low = np.searchsorted(sorted_key, test_key, "left")
        high = np.searchsorted(sorted_key, test_key, "right")
        has = np.where(high > low)[0]
        for c in range(_CANDIDATES):
            m = has[(high[has] - low[has]) > c]
            if len(m) == 0:
                break
            similarity = (test_sig[m] == train_sig[order[low[m] + c]]).mean(axis=1)
            best[m] = np.maximum(best[m], similarity)
    return (best >= threshold) | np.isin(test_exact, train_exact)
