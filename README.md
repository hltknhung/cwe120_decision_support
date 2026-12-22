# An Empirical Decision-Support Framework for CWE-120 Alert Prioritization Using Machine Learning

This repository accompanies the paper of the same title, submitted to KES-IDT 2027.

M. L. Méndez Pérez, J. G. Barco Pacheco, H. L. T. K. Nhung, R. Silhavy, P. Silhavy
Faculty of Applied Informatics, Tomas Bata University in Zlín, Czech Republic

## Overview

The study examines how security teams can decide which C/C++ functions to inspect first for CWE-120 (Buffer Copy without Checking Size of Input). Functions from the Draper VDISC benchmark are represented by static code metrics, token N-grams, or both, and are scored using linear and gradient-boosted classifiers. A decision layer turns these scores into review decisions in two settings: when missed functions and false alarms have different costs, and when only a fixed share of functions can be reviewed. Learned models are compared with API-call rules and with the Flawfinder static analyzer. Because the benchmark labels were produced by static analyzers, the evaluation measures agreement with these labels rather than the detection of verified vulnerabilities.

## Repository contents

| File | Purpose |
|---|---|
| `build_dataset.py`, `build_from_hdf5.py` | Prepare the benchmark data |
| `experiments_cwe120.py` | Representations, logistic regression models and statistical tests |
| `near_duplicates.py` | Near-duplicate analysis between training and test functions |
| `supp_experiments.py` | Structural-metric ablation and gradient-boosting models |
| `rq4_experiments.py`, `step3_experiments.py` | Rule baselines, Flawfinder baseline and robustness analyses |
| `rq4_lightgbm.py` | Cost-sensitive and capacity-constrained decision analysis |
| `make_tables.py`, `make_fig_decision_lgb.py` | Tables and figures |
| `run_all.py` | Runs the complete pipeline |
| `paper_results/` | Outputs of the runs reported in the paper |

## Requirements and data

Python 3.13 or later; the packages are listed in `requirements.txt`. The Draper VDISC dataset is not included and can be obtained from its authors (Russell et al., 2018; https://osf.io/d45bw/). Flawfinder 2.0.20 is required for the Flawfinder baseline.

## Usage

```bash
pip install -r requirements.txt
DATA_DIR=data python run_all.py
```

## License and terms of use

Copyright © 2026 the authors. All rights reserved. The code is made available for reviewing and verifying the results of the paper. Any other use, modification or redistribution requires the written permission of the authors (see `LICENSE`).

## Citation

Please cite the paper once it is published.
