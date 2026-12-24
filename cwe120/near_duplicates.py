"""Near-duplicates between test and training functions: MinHash over abstracted token 3-shingles
(identifiers and literals abstracted), with locality-sensitive hashing to find candidate pairs."""
import hashlib
import re

import numpy as np

from .config import MINHASH_PERMUTATIONS, NEAR_DUPLICATE_JACCARD, SEED

_COMMENT = re.compile(r"//[^\n]*|/\*.*?\*/", re.S)
_STRING = re.compile(r'"(?:\\.|[^"\\\n])*"')
_TOKEN = re.compile(r"[A-Za-z_]\w*|\d[\w.]*|==|!=|<=|>=|&&|\|\||->|\+\+|--|<<|>>|[^\s\w]")
_KEYWORDS = set("""auto break case char const continue default do double else enum extern float for goto if inline
int long register return short signed sizeof static struct switch typedef union unsigned void volatile while class
namespace new delete try catch throw template typename public private protected virtual bool true false nullptr""".split())
_BANDS, _ROWS, _CANDIDATES = 12, 5, 8
_PRIME = np.uint64(1_000_003)


class _Fingerprinter:
    def __init__(self, n_permutations=MINHASH_PERMUTATIONS, seed=SEED):
        rng = np.random.default_rng(seed)
        self.a = rng.integers(1, 2**61 - 1, n_permutations, dtype=np.uint64) | np.uint64(1)
        self.b = rng.integers(0, 2**61 - 1, n_permutations, dtype=np.uint64)
        self.symbols = {}
        self.identifier, self.number = self._id("<ID>"), self._id("<NUM>")

    def _id(self, token):
        return self.symbols.setdefault(token, len(self.symbols) + 1)

    def __call__(self, code):
        """Exact hash after removing comments and whitespace, and the MinHash signature of abstracted 3-shingles."""
        without_comments = _COMMENT.sub(" ", code)
        exact = int.from_bytes(hashlib.blake2b(" ".join(_STRING.sub('""', without_comments).split()).encode(),
                                               digest_size=8).digest(), "little")
        tokens = _TOKEN.findall(_STRING.sub(" ", without_comments))
        ids = np.fromiter((self.number if t[0].isdigit()
                           else self._id(t) if (t in _KEYWORDS or not (t[0].isalpha() or t[0] == "_"))
                           else self.identifier for t in tokens), dtype=np.uint64, count=len(tokens))
        shingles = ids if len(ids) < 3 else (ids[:-2] * _PRIME + ids[1:-1]) * _PRIME + ids[2:]
        shingles = np.unique(shingles if len(shingles) else np.zeros(1, np.uint64))
        signature = ((shingles[None, :] * self.a[:, None] + self.b[:, None]) >> np.uint64(32)).min(axis=1)
        return exact, signature.astype(np.uint32)

    def many(self, source):
        exact, signatures = zip(*(self(code) for code in source))
        return np.array(exact, dtype=np.uint64), np.vstack(signatures)


def _band_keys(signatures):
    keys = []
    for band in range(_BANDS):
        block = signatures[:, band * _ROWS:(band + 1) * _ROWS].astype(np.uint64)
        key = np.zeros(len(signatures), np.uint64)
        for j in range(_ROWS):
            key = key * np.uint64(0x9E3779B97F4A7C15) + block[:, j] + np.uint64(j)
        keys.append(key)
    return keys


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
