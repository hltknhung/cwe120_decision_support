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

# token N-grams (M2)
NGRAM_RANGE = (1, 3)
VOCABULARY_SIZE = 20_000
MIN_DOCUMENT_FREQUENCY = 5
VOCABULARY_SAMPLE = 100_000          # training functions used to learn the vocabulary and IDF weights

# logistic regression: C and class weight selected by validation PR-AUC
LR_C_GRID = [0.1, 1, 10]
LR_CLASS_WEIGHTS = [None, "balanced"]
LR_MAX_ITER = 300

# LightGBM (early stopping on validation average precision)
LIGHTGBM = dict(n_estimators=1000, learning_rate=0.1, num_leaves=63, min_child_samples=50,
                colsample_bytree=0.5, max_bin=63)
LIGHTGBM_EARLY_STOPPING = 50

# evaluation and decision analysis
N_BOOTSTRAP = 1000
ALPHA = 0.05
COST_RATIOS = [1, 1.5, 2, 3, 5, 10, 20, 50, 100]
REVIEW_BUDGETS = [0.005, 0.01, 0.02, 0.03, 0.05, 0.075, 0.10]

# robustness
VOCABULARY_SEEDS = [1, 2]            # further vocabulary samples (the main sample uses SEED)
CONVERGED_MAX_ITER = 5000
NEAR_DUPLICATE_JACCARD = 0.8
MINHASH_PERMUTATIONS = 60
