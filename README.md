# CWE-120 Decision-Support Paper Artifact

This repository contains the code and selected result files needed to inspect and reproduce the experiments reported in the paper:

**An Empirical Decision-Support Framework for CWE-120 Alert Prioritization Using Machine Learning**

## Scope

This is a paper-specific research artifact. 

- Static code metrics (M1), token N-grams (M2), and their combination (M3).
- Logistic-regression and LightGBM classifiers.
- API-call rules and the Flawfinder baseline.
- Cost-sensitive alert selection and capacity-constrained prioritization.
- Reported supplementary comparisons, tables, and decision-analysis figure generation.

## Repository structure

```text
.
├── build_from_hdf5.py
├── experiments_cwe120.py
├── supp_experiments.py
├── step3_experiments.py
├── rq4_lightgbm.py
├── make_tables.py
├── make_fig_decision_lgb.py
├── reproduce.py
├── requirements.txt
└── README.md
```

## Data

The Draper VDISC dataset: Obtain it from the official source:

https://osf.io/d45bw/

Place the official HDF5 partition files (`VDISC_train.hdf5`, `VDISC_validate.hdf5`, and `VDISC_test.hdf5`) in a directory named `data/`, or set the `DATA_DIR` environment variable to their location.

The preparation script creates `vdisc_clean.csv` from these files. Set `CSV_PATH` to its location. 

## Environment

The scripts were developed for Python 3.13 or later. Install the listed dependencies:

```bash
python -m venv .venv
# Activate the environment, then:
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Flawfinder 2.0.20 is used for the static-analysis baseline and is pinned in `requirements.txt`.

## Reproduction

After placing the data as described above, run:

```bash
python reproduce.py
```

The pipeline prepares the data if needed, runs the main experiments, supplementary comparisons, rule and Flawfinder baselines, LightGBM experiments, and decision analysis. 

For a prepared dataset:

```bash
DATA_DIR=/path/to/vdisc python reproduce.py
```

The experiments can be computationally intensive. 

## Citation

Please cite the associated paper when using this artifact. Add the final bibliographic information here after publication.

## License and dataset terms

The code is provided under the terms in `LICENSE`. The Draper VDISC dataset is not included and remains subject to its own terms of use.
