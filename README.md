# CARE-BF: Risk-Controlled Walltime Tightening for EASY Backfilling (Anonymized Code and Results)

This repository contains the source code and processed results for the manuscript
"Risk-Controlled Walltime Tightening for EASY Backfilling: Decoupling Reservation and Admission Estimates".

## Contents

- `src/e0_download*.py`, `src/e0_stats.py`: download and parse public Parallel Workloads Archive (PWA) traces; E0 user-estimate overestimation statistics.
- `src/p1_predict_calibrate.py`: causal feature construction, XGBoost point predictor, split-conformal calibration, ACI calibration diagnostics.
- `src/p2_easy_sim.py`: discrete-event EASY backfilling simulator (user estimates, point predictions, conformal bounds, oracle).
- `src/p3_conditional_tighten.py`, `src/p3_sim.py`: conditional conformal tightening (quantile regression on log(T/req) + split conformal) and hybrid reservation/admission simulation.
- `src/p4_s6_experiments.py`: full S6 method (risk-budgeted admission, SPT selection, ACI), delta frontier, drift, sanity checks.
- `src/p5_e3_folds.py`: 5 traces x 5 rolling-origin folds paired evaluation, H1 check, Wilcoxon/bootstrap/Cliff's delta tests.
- `src/p6_e5_drift.py`: multi-seed drift study (slow, fast, phase-shift) for static vs ACI budgets.
- `src/p7_e6_sensitivity.py`: sensitivity to ACI step size, calibration window, load scaling, and cross-trace transfer.
- `src/p8_e6b_audit.py`: leakage audit (temporal splits, future-perturbation, feature isolation, calibration isolation).
- `src/p9_e8_tests.py`: unit tests (hand examples, invariants, exact-bound zero-overrun, monotonicity, EASY load curves).
- `src/p10_main_table.py`: main-table aggregation (main traces vs boundary traces) and paired tests.
- `results/`: all CSV/JSON/NPZ outputs used in the paper tables and figures.

## Data

The five workload traces (SDSC-SP2-1998, SDSC-BLUE-2000, HPC2N-2002, LANL-CM5-1994, DAS2-fs4-2003) are publicly available from the Parallel Workloads Archive: https://www.cs.huji.ac.il/labs/parallel/workload/

## Environment

Python 3.12, numpy, pandas, scikit-learn, xgboost (CPU only). No GPU is required.

## Reproducing

Run scripts in numerical order (e0 -> p1 -> p2 -> p3 -> p4 -> p5 -> p6 -> p7 -> p8 -> p9 -> p10).
Paths are configured for a local workspace; adjust the `ROOT`/`DATA` constants at the top of each script if needed.
