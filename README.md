# An Empirical Decision-Support Framework for CWE-120 Alert Prioritization Using Machine Learning

Code accompanying the paper of the same title (KES-IDT 2027).

M. L. Méndez Pérez, J. G. Barco Pacheco, H. L. T. K. Nhung, R. Silhavy, P. Silhavy

## Overview

The study examines how security teams can decide which C/C++ functions to inspect first for CWE-120 (Buffer Copy without Checking Size of Input). Functions from the Draper VDISC benchmark are represented by static code metrics, token N-grams, or both, and are scored with logistic regression and gradient-boosting classifiers. A decision layer turns these scores into review decisions when missed functions and false alarms have different costs, or when only a fixed share of functions can be reviewed. Learned models are compared with API-call rules and the Flawfinder static analyzer. Model settings, decision thresholds and the compared models are selected on validation data; the test partition is used only for the final evaluation.

## Repository structure

```
run_all.py               runs the complete study
cwe120/
  config.py              settings of the study
  data.py                Draper VDISC partitions
  features.py            static metrics (M1, M1s), token N-grams (M2), combination (M3)
  models.py              logistic regression, gradient boosting, LightGBM; selection on validation data
  evaluation.py          test metrics, paired bootstrap intervals, significance tests
  baselines.py           API-call rules and Flawfinder (FF-120)
  decision.py            cost-sensitive alert selection and capacity-constrained prioritization
  near_duplicates.py     near-duplicates between test and training functions
```

## Requirements and data

Python 3.13 or later; install the packages with `pip install -r requirements.txt`. Flawfinder 2.0.20 is installed with them.

The Draper VDISC dataset is not included. Download the official HDF5 partitions from https://osf.io/d45bw/ (Russell et al., 2018) and place them in `data/`.

## Usage

```bash
python run_all.py --data-dir data
```

Results are written as CSV files to `results/`. A complete run on a CPU takes several hours.

## License

Copyright © 2026 the authors. All rights reserved. The code is made available for reviewing and verifying the results of the paper; any other use requires the written permission of the authors (see `LICENSE`).

## Citation

Please cite the paper once it is published.
