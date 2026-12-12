# EngineSense — Project Roadmap

This roadmap defines the phased engineering delivery plan for **EngineSense — Engine Health Monitoring & Remaining Useful Life Prediction**.

---

## Phase 1: Environment, Dataset Exploration & Architecture *(Completed)*

- [x] Inspect workspace and local toolchain (Apple Silicon `arm64`, Conda, Git)
- [x] Initialize Git repository with clean `.gitignore` and modular directory layout
- [x] Create isolated `enginesense` Conda environment and lock dependencies (`environment.yml`, `requirements.txt`)
- [x] Download and verify official NASA C-MAPSS `FD001` files (`train_FD001.txt`, `test_FD001.txt`, `RUL_FD001.txt`)
- [x] Validate schema, row/engine/cycle counts, monotonic cycle order, duplicates, missing values, and RUL alignment
- [x] Build and execute `notebooks/01_dataset_exploration.ipynb` with exploratory figures saved under `reports/figures/`
- [x] Identify constant and near-constant sensors strictly from `train_FD001.txt`
- [x] Document empirical findings in `DATASET_REPORT.md` and design in `ARCHITECTURE.md` & `ROADMAP.md`

**Exit Criteria:** All cells in `01_dataset_exploration.ipynb` execute cleanly without error, figures and reports reflect exact observed dataset metrics, and zero modeling or dashboard code is prematurely added.

---

## Phase 2: Leakage-Safe Data Preparation & Time-Series Feature Engineering *(Completed)*

- [x] Implement centralized pipeline configuration (`config/pipeline_config.yaml`, `src/config.py`)
- [x] Implement reusable data loading and automated integrity validation (`src/data_loader.py`, `src/validation.py`)
- [x] Implement raw and piecewise-capped RUL target calculation (`src/targets.py`)
- [x] Implement engine-ID group splitting (`GroupShuffleSplit` 80/20, `GroupKFold` 5-fold) and save `split_metadata.json` (`src/splitting.py`)
- [x] Implement deterministic pre-failure endpoint validation cutoff protocol (`src/validation_protocol.py`)
- [x] Implement strictly causal rolling mean/std, lags, diffs, and OLS slope features (`src/features.py`)
- [x] Implement train-fitted sensor selection, imputation, and scaled/unscaled preprocessing (`src/preprocessing.py`)
- [x] Execute `notebooks/02_preprocessing_and_feature_engineering.ipynb` and pass `pytest` causality & integrity suite
- [x] Document preprocessing decisions and empirical split statistics in `PREPROCESSING_REPORT.md`

**Exit Criteria:** `pytest` passes all ingestion, split, preprocessing, and causality tests; `02_preprocessing_and_feature_engineering.ipynb` runs end-to-end with zero errors.

---

## Phase 3: Baseline & Ensemble Modeling, Evaluation & Interpretation

- [ ] Train and cross-validate cycle-only and Ridge Regression baselines via 5-fold `GroupKFold`
- [ ] Train and compare Random Forest and Gradient Boosting regressors using identical engine splits
- [ ] Compare raw vs. piecewise-capped (`125`) RUL targets and `s6_P15` retention vs. exclusion using CV & endpoint validation
- [ ] Evaluate with MAE, RMSE, and R², plus multi-cutoff error breakdown across lifecycle stages
- [ ] Perform feature importance and permutation importance analysis to connect model behavior to physical sensor degradation
- [ ] Execute single final evaluation on untouched `test_FD001.txt` against `RUL_FD001.txt` and serialize best pipeline to `models/`

**Exit Criteria:** Reproducible training script, logged cross-validation vs. endpoint vs. final test metrics, and documented model evaluation report.

---

## Phase 4: Batch Prediction, Streamlit Dashboard & Portfolio Polish

- [ ] Implement automated batch prediction script/CLI (`src/predict.py`) outputting predicted RUL and health status tiers
- [ ] Build interactive Streamlit dashboard (`app/streamlit_app.py`) for fleet health overview, engine sensor trajectory inspection, and batch CSV/TXT scoring
- [ ] Add end-to-end integration tests for batch prediction and artifact loading
- [ ] Author interview-ready `README.md` with architecture diagram, key metrics, usage instructions, and domain disclaimer
- [ ] *(Optional, if MATLAB access is available)* Add and verify MATLAB analytical script(s) for sensor trend / degradation diagnostics
