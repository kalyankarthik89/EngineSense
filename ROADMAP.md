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

## Phase 3: Baseline & Ensemble Modeling, Evaluation & Interpretation *(Completed)*

- [x] Train and cross-validate Dummy, cycle-only, and Ridge Regression baselines via 5-fold `GroupKFold` (`src/models.py`, `src/train.py`)
- [x] Train and compare Random Forest and HistGradientBoosting regressors using identical saved engine folds
- [x] Run staged ablations: feature engineering (`Exp A`), raw vs. capped `125` RUL (`Exp B`), and `s6_P15` retention vs. exclusion (`Exp C`)
- [x] Evaluate with MAE, RMSE, R², signed error, NASA PHM asymmetric score (`src/metrics.py`), and multi-cutoff lifecycle breakdown (`src/evaluate.py`)
- [x] Perform descriptive permutation, sensor-grouped, Ridge coefficient, and Random Forest importance analyses
- [x] Freeze CV selection, evaluate once on 20 held-out validation endpoints, serialize `models/selected_model.joblib`, execute Notebook 03, and document in `MODEL_TRAINING_REPORT.md`

**Exit Criteria:** Reproducible `python -m src.train` CLI, logged CV vs. held-out metrics, executed Notebook 03, passing `pytest` suite, and verified development artifact (`test_FD001.txt` remains isolated).

---

## Phase 4: Final Model Evaluation, Reproducible Inference & Batch Prediction *(Completed)*

- [x] Preserve 80-engine development artifacts and refit frozen model + baselines on all `100` official training engines (`src/final_train.py`)
- [x] Execute one-shot official evaluation on `test_FD001.txt` vs. `RUL_FD001.txt`, baseline comparisons, and true-RUL band analysis (`src/final_evaluate.py`)
- [x] Implement trusted inference module, demonstration health categories, and CSV/JSON batch CLI (`src/predict.py`)
- [x] Generate official test visualizations (`19_`–`25_`), execute `notebooks/04_final_evaluation_and_inference.ipynb`, pass integration tests, and document in `FINAL_EVALUATION_REPORT.md`

**Exit Criteria:** Verified `final_model.joblib`, exact equality between batch CLI and evaluation outputs, executed Notebook 04, and full `pytest` pass.

---

## Phase 5: Streamlit Dashboard, Application Testing & Portfolio Presentation *(Completed)*

- [x] Build interactive 6-page Streamlit dashboard (`app/streamlit_app.py`, `app/views/`, `app/data_service.py`, `app/charts.py`, `app/components.py`)
- [x] Add dashboard unit, causal replay, upload validation, missing-artifact, and `AppTest` smoke tests (`tests/test_dashboard.py`)
- [x] Verify live desktop (`1440×900`) and mobile (`390×844`) rendering, uploads, and downloads in Chromium and capture `docs/screenshots/*.png`
- [x] Author `DASHBOARD_REPORT.md` and initial `README.md` with architecture, measured results, screenshots, and disclaimers

**Exit Criteria:** All 36 `pytest` checks pass, live browser QA verified with zero console/runtime errors, and clean portfolio screenshots committed locally.

---

## Phase 6: Final QA, Reproducibility, GitHub CI & Release Preparation *(Completed)*

- [x] Audit repository files, commit history, `.gitignore`, secrets, and symlink cleanup (`13d4bf1`)
- [x] Implement checksum-verified NASA downloader (`scripts/download_dataset.py`) and one-command `Makefile`
- [x] Configure two-stage GitHub Actions CI (`.github/workflows/ci.yml`) and release tests (`tests/test_release_and_dataset_script.py`)
- [x] Verify full fresh-clone installation, data download, frozen model recreation, batch CLI, and 39-test `pytest` suite
- [x] Author `MODEL_CARD.md`, `DEMO_SCRIPT.md`, `INTERVIEW_GUIDE.md`, `RELEASE_REPORT.md`, and polished `README.md`
- [ ] User action: push final release commit to GitHub and verify remote CI execution
- [ ] *(Optional, if MATLAB access is available)* Add and verify MATLAB analytical script(s) for sensor trend / degradation diagnostics
