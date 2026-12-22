"""
Runs the complete pipeline of the paper in order:  python run_all.py

Stages (select with STAGES, e.g. STAGES=rq4,step3,decision python run_all.py):
  data      build vdisc_clean.csv from the Draper VDISC HDF5 files (or the original CSV files) in DATA_DIR
  main      experiments_cwe120.py   LR on M1, M2, M3, M1s and GB on M1, M1s; bootstrap; Tables 1-2 (LR rows)
  neardup   near_duplicates.py      near-duplicates between test and training functions (Jaccard >= 0.8)
  tables    make_tables.py          LaTeX tables and result sentences of the main run, incl. near-duplicate re-evaluation
  supp      supp_experiments.py     all measures for M1s-LR, M1-GB, M1s-GB (Table 2, lower block)
  rq4       rq4_experiments.py      R-any/R-copy rules, cost-sensitive thresholds, bootstrap cost differences
  step3     step3_experiments.py    Flawfinder baseline, LightGBM, M3 convergence, vocabulary seeds, review budgets
  rq4lgb    rq4_lightgbm.py         LightGBM added to the decision analysis (cost mode, review budgets, Fig. 2, Table 3)
  decision  make_fig_decision_lgb.py  Fig. 2 of the paper from the outputs of rq4lgb

Every stage skips work whose outputs already exist, so an interrupted run can simply be started again.
Environment: DATA_DIR (folder with the downloaded data, default "data"), CSV_PATH (default vdisc_clean.csv).
"""
import glob, os, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))
os.chdir(HERE)
os.environ.setdefault("DATA_DIR", "data")
os.environ.setdefault("CSV_PATH", "vdisc_clean.csv")
os.environ.setdefault("FIT_SAMPLE", "100000")
ALL = ["data", "main", "neardup", "tables", "supp", "rq4", "step3", "rq4lgb", "decision"]
STAGES = [s.strip() for s in os.environ.get("STAGES", ",".join(ALL)).split(",") if s.strip()]


def run(script, **env):
    print(f"\n=== {script} {env or ''} ===", flush=True)
    r = subprocess.run([sys.executable, "-u", script], env={**os.environ, **env})
    if r.returncode != 0:
        sys.exit(f"{script} stopped (exit code {r.returncode}). Fix the problem and run `python run_all.py` again.")


if "data" in STAGES:
    if os.path.exists(os.environ["CSV_PATH"]):
        print("Using existing", os.environ["CSV_PATH"])
    elif glob.glob(os.path.join(os.environ["DATA_DIR"], "**", "*.hdf5"), recursive=True) + \
            glob.glob(os.path.join(os.environ["DATA_DIR"], "**", "*.h5"), recursive=True):
        run("build_from_hdf5.py")
    else:
        run("build_dataset.py")          # original CSV release (VDISC_train_parte*.csv, VDISC_validate.csv, VDISC_test.csv)

if "main" in STAGES:
    run("experiments_cwe120.py")

if "neardup" in STAGES:
    # vdisc_clean.csv holds the complete official partitions, so part B is the full-partition analysis.
    run("near_duplicates.py", PART="B")

if "tables" in STAGES:
    run("make_tables.py")

if "supp" in STAGES:
    run("supp_experiments.py")

if "rq4" in STAGES:
    run("rq4_experiments.py")

if "step3" in STAGES:
    run("step3_experiments.py", OUT="results_step3")

if "rq4lgb" in STAGES:
    run("rq4_lightgbm.py", STEP3_DIR="results_step3", OUT="results_rq4_lgb")

if "decision" in STAGES:
    run("make_fig_decision_lgb.py", RES="results_rq4_lgb", OUT="results_rq4_lgb")

print("\nDONE. Outputs: results/, results_supp/, results_rq4/, results_step3/, results_rq4_lgb/ and table_*.tex")
