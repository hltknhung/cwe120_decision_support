"""Settings of the study."""

SEED = 42
TARGET = "CWE-120"
CODE_COLUMN = "functionSource"
LABELS = ["CWE-119", "CWE-120", "CWE-469", "CWE-476", "CWE-other"]

# API calls counted in M1 (lexical part) and the subset that writes into a destination buffer (R-copy)
API_CALLS = ["strcpy", "strcat", "sprintf", "gets", "memcpy", "memmove",
             "scanf", "malloc", "free", "strncpy", "alloca"]
COPY_CALLS = ["strcpy", "strcat", "sprintf", "gets", "memcpy", "memmove", "scanf", "strncpy"]
N_STRUCTURAL = 10

# further vocabulary samples (the main sample uses SEED)
CONVERGED_MAX_ITER = 5000
NEAR_DUPLICATE_JACCARD = 0.8
MINHASH_PERMUTATIONS = 60
