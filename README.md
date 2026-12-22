# An Empirical Decision-Support Framework for CWE-120 Alert Prioritization Using Machine Learning

Replication package for the paper submitted to KES-IDT 2027:

> M. L. Méndez Pérez, J. G. Barco Pacheco, H. L. T. K. Nhung, R. Silhavy, P. Silhavy.
> *An Empirical Decision-Support Framework for CWE-120 Alert Prioritization Using Machine Learning.*
> Faculty of Applied Informatics, Tomas Bata University in Zlín.

> **All experiments use the complete official Draper VDISC partitions** (1,019,471 / 127,476 / 127,419 functions). The stratified reduced sample (`build_reduced_sample.py`, 100k / 30k / 30k functions) belonged to an earlier version of the study; it is not used for any result in the paper and is not part of this repository.

The code compares three representations of C/C++ functions for predicting the CWE-120 label of Draper VDISC:

| Config | Representation | Dim. |
|---|---|---|
| M1 | 21 regex metrics: 10 structural metrics + 11 API-call counts | 21 |
| M1s | the 10 structural metrics only | 10 |
| M2 | TF-IDF token 1–3-grams | 20,000 |
| M3 | M1 + M2 | 20,021 |

These are compared with three rules: **R-copy** (calls one of 8 copy/format APIs), **R-any** (calls any of the 11 APIs) and **FF-120** (Flawfinder 2.0.20 reports a CWE-120 finding at level ≥ 1). The comparison uses a decision layer with two modes: cost mode (threshold selected on validation data for a cost ratio *r*) and capacity mode (review the top *k*% of the ranking).

> **Important.** Draper VDISC labels were produced by static-analysis tools, one of which is Flawfinder. All results measure **agreement with these tool-generated labels**, not the detection of verified vulnerabilities. The dataset has no project identifiers, so the results say nothing about generalization to unseen projects.

---

## 1. Where each result of the paper comes from

`paper_results/` holds only the outputs behind the numbers reported in the paper, so every number can be checked without rerunning anything.

| Paper element | Script | Archived output |
|---|---|---|
| Table 1 (LR settings and thresholds) | `experiments_cwe120.py` → `make_tables.py` | `paper_results/main_run/table_hyper.tex` |
| Table 2 (LR on M1, M2, M3) and the Bonferroni-corrected pairwise tests (Section 4.1) | `experiments_cwe120.py` → `make_tables.py` | `paper_results/main_run/table_main.tex`, `table_pairwise.tex` |
| Tables 1–2: GB rows and M1s rows | `supp_experiments.py` | `paper_results/supplementary_gb/` |
| Tables 1–2: LightGBM rows; exploratory LightGBM differences (Section 4.1) | `step3_experiments.py` (Part 4) | `paper_results/step3/lightgbm.csv` |
| Rules versus models: FF-120, R-copy, R-any, retrained LR models, Flawfinder ranking (Section 4.2) | `step3_experiments.py` (Part 1) | `paper_results/step3/rules_vs_models.csv` |
| Retrained LR models reproduce the PR-AUC of Table 2 within 0.001 (Section 4.2) | `rq4_experiments.py` | `paper_results/lr_retraining/reproduction_pr_auc.csv`, `rq4_log.txt` |
| 741 labeled functions not flagged by FF-120: recall of LR and LightGBM (Section 4.2) | `rq4_lightgbm.py` | `paper_results/rq4_lightgbm/strata_not_FF-120.csv` |
| Table 3, cost mode, rule costs (R-copy 0.546–2.028, R-any 0.514–2.211) | `rq4_lightgbm.py` | `paper_results/rq4_lightgbm/table_decision_map_lgb.tex`, `costs_with_lightgbm.csv`, `cost_differences_with_lightgbm.csv` |
| Capacity mode: workload at the F1 thresholds (+1,188 / +1,031; −210 / −785) | `experiments_cwe120.py` → `make_tables.py` | `paper_results/main_run/table_confusion.tex` |
| Capacity mode: review budgets 0.5–10% | `rq4_lightgbm.py` | `paper_results/rq4_lightgbm/review_budgets_with_lightgbm.csv` |
| Fig. 2 | `rq4_lightgbm.py` → `make_fig_decision_lgb.py` | `paper_results/rq4_lightgbm/fig_decision_paper.png` |
| Robustness: near-duplicates (24.4%; PR-AUC change < 0.008) | `near_duplicates.py` → `make_tables.py` | `paper_results/main_run/table_dupstats.tex`, `table_dedup.tex` |
| Robustness: vocabulary samples, M3 without the iteration limit | `step3_experiments.py` (Parts 2–3) | `paper_results/step3/seed_robustness*.csv`, `m3_convergence.csv` |

`paper_results/step3/scores_seed42.npz` (retrained LR models), `flawfinder_test.npz` (Flawfinder on every test function) and `paper_results/rq4_lightgbm/lgb_scores_M*.npz` (LightGBM) hold the per-function scores, so the decision analysis can be repeated without retraining. For example, to redraw Fig. 2 from the archived results:

```bash
RES=paper_results/rq4_lightgbm OUT=check python make_fig_decision_lgb.py
```

---

## 2. Data

Draper VDISC (Russell et al., ICMLA 2018) is **not** included. Download the three HDF5 files (about 1 GB) from https://osf.io/d45bw/ and put them in `data/`:

```
data/VDISC_train.hdf5   data/VDISC_validate.hdf5   data/VDISC_test.hdf5
```

The official 80:10:10 partition is used unchanged: 1,019,471 training, 127,476 validation and 127,419 test functions (CWE-120 rate 3.73%, 3.73%, 3.84%). The earlier CSV release (`VDISC_train_parte*.csv`, `VDISC_validate.csv`, `VDISC_test.csv`) is also accepted; `run_all.py` picks the matching builder.

---

## 3. Installation

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

The main run used Python 3.14.5, scikit-learn 1.9.1, NumPy 2.4.6 and pandas 3.1.1; the reruns for Tables 1–3 and Fig. 2 used Google Colab (Python 3.13). Flawfinder 2.0.20 is installed by `requirements.txt` and called as a command-line program.

---

## 4. Running

Everything, in order (stages skip work whose outputs already exist, so an interrupted run can simply be restarted):

```bash
python run_all.py
```

Selected stages only:

```bash
STAGES=rq4,step3,rq4lgb,decision python run_all.py
```

| Stage | Script | What it does | Approx. time (Colab CPU) |
|---|---|---|---|
| `data` | `build_from_hdf5.py` / `build_dataset.py` | builds `vdisc_clean.csv` | minutes |
| `main` | `experiments_cwe120.py` | features, LR grid on M1/M2/M3/M1s, GB, thresholds, bootstrap | several hours |
| `neardup` | `near_duplicates.py` | MinHash near-duplicates test vs. training | < 1 h |
| `tables` | `make_tables.py` | LaTeX tables of the main run | seconds |
| `supp` | `supp_experiments.py` | M1s-LR, M1-GB, M1s-GB with all measures | < 1 h |
| `rq4` | `rq4_experiments.py` | rules, cost-sensitive thresholds, bootstrap cost differences | 1–2 h |
| `step3` | `step3_experiments.py` | Flawfinder, LightGBM, M3 convergence, vocabulary seeds, review budgets | about 4 h |
| `rq4lgb` | `rq4_lightgbm.py` | LightGBM scores on M1–M3 (same settings as `step3`), cost mode and review budgets with LightGBM, Fig. 2, Table 3 | about 4 h |
| `decision` | `make_fig_decision_lgb.py` | Fig. 2 from the outputs of `rq4lgb` | seconds |

On Google Colab, open `notebooks/reproduce_colab.ipynb`, set `REPO_URL`, and choose *Runtime → Run all*. It downloads the data and runs `run_all.py`; with `USE_DRIVE = True` the results are kept in Google Drive (folder `cwe120_run`).

To add LightGBM to the decision analysis without rerunning anything else, build `vdisc_clean.csv` (stage `data`) and run only the new stage against the archived LR and Flawfinder scores:

```bash
CSV_PATH=vdisc_clean.csv STEP3_DIR=paper_results/step3 OUT=results_rq4_lgb python rq4_lightgbm.py
```

The script first checks that the archived scores match the rows of the CSV, then that the retrained LightGBM models reproduce the archived test PR-AUC (0.308, 0.513, 0.524; `check_scores.csv`). In the archived run (`paper_results/rq4_lightgbm/log.txt`, Colab CPU, about 4 h) both checks passed: LightGBM stopped after the same number of rounds (105, 407, 649) and reproduced PR-AUC and F1 to four decimals. `notebooks/run_rq4_lightgbm_colab.ipynb` runs this stage alone on Colab.

Useful environment variables: `DATA_DIR` (default `data`), `CSV_PATH` (default `vdisc_clean.csv`), `FIT_SAMPLE` (vocabulary sample, default 100000), `N_BOOT` (bootstrap resamples, default 1000), `LGB_ROUNDS` (maximum LightGBM rounds, default 1000).

---

## 5. Protocol (as described in the paper)

- **Partitions.** Official train/validation/test files. Functions labeled only with other CWEs are negatives. Test labels are used only to report outcomes, never to choose a model, threshold or rule.
- **M1.** 21 regex counts on the function source (each record is one function; no AST): lines, non-empty lines, comment lines, tokens, average line length, approximate cyclomatic complexity, maximum brace depth, counts of `*`, `[` and calls, plus matches of `\bname\s*\(` for `strcpy, strcat, sprintf, gets, memcpy, memmove, scanf, malloc, free, strncpy, alloca`. Transformed with log(1+x), standardized with training statistics, clipped to [−5, 5].
- **M2.** Comments and double-quoted string literals removed; preprocessor directives and character literals kept and tokenized like other code; case preserved. Token regex: `[A-Za-z_]\w*|\d+|==|!=|<=|>=|&&|\|\||->|\+\+|--|[^\s\w]`. Contiguous 1–3-grams, sublinear TF-IDF, L2 norm, 20,000 most frequent N-grams with `min_df = 5`. Vocabulary and IDF learned on a random sample of 100,000 training functions (seed 42) and applied unchanged to all partitions.
- **Models.** L2 logistic regression (L-BFGS, `max_iter = 300`); `C ∈ {0.1, 1, 10}` and class weight (none/balanced) selected by validation PR-AUC; threshold maximizing validation F1. GB: `HistGradientBoostingClassifier` defaults. LightGBM: learning rate 0.1, 63 leaves, ≥ 50 samples per leaf, 50% features per tree, 63 bins, early stopping after 50 rounds on validation average precision. Seed 42 throughout.
- **Statistics.** 1,000 bootstrap resamples of the test functions, paired by function index so all policies are scored on the same resamples. The Bonferroni family is the three LR comparisons for RQ1–RQ2 (α = 0.0167); all other comparisons are exploratory (95% intervals only).
- **Rules.** R-copy and R-any were fixed from M1's API list before test results were examined. FF-120 flags a function if Flawfinder reports at least one CWE-120 finding at risk level ≥ 1; its ranking score is the highest CWE-120 level, ties broken by the number of such findings. All three rules are fixed alert sets.
- **Cost mode.** Cost = FP + r·FN for r ∈ {1, 1.5, 2, 3, 5, 10, 20, 50, 100}, equal review effort per alert. For each LR and LightGBM model and r the threshold minimizing the validation cost is applied once to test. Costs are normalized by the cheaper trivial policy (no alert: rP; flag all: N − P), for reporting only.
- **Capacity mode.** Recall and precision when the top 0.5, 1, 2, 3, 5, 7.5 and 10% of test functions are reviewed.
- **Near-duplicates.** Comments and literals removed, identifiers and numbers abstracted, token 3-shingles, MinHash with 60 permutations and LSH (12 bands × 5 rows); threshold 0.8, fixed in advance (0.9 also reported).

---

## 6. Notes on reproducibility

- The decision analyses (`rq4`, `step3`) retrain the three selected LR models with the reported settings, because the main run kept aggregated tables, not per-function scores. The retrained models reproduce the reported test PR-AUC to within 0.001 (`paper_results/lr_retraining/reproduction_pr_auc.csv`). F1 at the validation-F1 threshold is more sensitive: M1 0.406 (Table 2: 0.406), M2 0.515 (0.514), M3 0.518 (0.521). M3 stops at the 300-iteration limit of L-BFGS before convergence (`ConvergenceWarning` in the logs), so small numerical differences between runs change its weights and its F1 threshold (recall 0.669 vs. 0.677). The paper therefore reports 0.406–0.518 for the retrained models in Section 4.2, and the main-run values in Table 2.
- `paper_results/step3/scores_seed42.npz` holds the validation and test scores of the retrained LR models, and `flawfinder_test.npz` the Flawfinder results for every test function, so the decision analysis can be rerun without retraining.
- The raw CSV outputs of the original main run were not kept; `paper_results/main_run/` contains the LaTeX tables generated from them. A rerun of the `main` stage regenerates them.
- Flawfinder 2.0.20 may differ from the version used to build Draper VDISC, and the other two labeling tools are not available, so the 85% overlap applies to Flawfinder only.

---

## 7. Repository layout

```
.
├── README.md, LICENSE, requirements.txt, .gitignore
├── run_all.py                 # runs all stages in order
├── build_from_hdf5.py         # HDF5 files -> vdisc_clean.csv
├── build_dataset.py           # original CSV release -> vdisc_clean.csv
├── experiments_cwe120.py      # main run: features, LR/GB, thresholds, bootstrap
├── near_duplicates.py         # MinHash near-duplicate analysis
├── make_tables.py             # LaTeX tables of the main run
├── supp_experiments.py        # supplementary GB and M1s configurations
├── rq4_experiments.py         # rules, cost-sensitive thresholds, bootstrap cost differences
├── step3_experiments.py       # Flawfinder baseline, LightGBM, robustness, review budgets
├── rq4_lightgbm.py            # LightGBM in the decision analysis (cost mode, review budgets)
├── make_fig_decision_lgb.py   # Fig. 2 of the paper with LightGBM
├── notebooks/
│   ├── reproduce_colab.ipynb        # whole pipeline on Colab
│   └── run_rq4_lightgbm_colab.ipynb # LightGBM decision analysis only
└── paper_results/             # outputs behind the numbers in the paper (see Section 1)
    ├── main_run/              # Tables 1-2 (LR), pairwise tests, F1-threshold workload, near-duplicates
    ├── supplementary_gb/      # GB and M1s rows
    ├── step3/                 # LightGBM rows, rules vs. models, robustness, LR and Flawfinder scores
    ├── lr_retraining/         # reproduction check of the retrained LR models
    └── rq4_lightgbm/          # Table 3, review budgets, Fig. 2, LightGBM scores
```

## License

Code: MIT (see `LICENSE`). Draper VDISC remains under its original license (CC BY 4.0) and terms of use.

## Citation

Please cite the paper once it is published.
