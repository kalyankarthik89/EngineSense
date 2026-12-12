# EngineSense — Phase 6 Release & Verification Report

> **Scope:** Documents the final repository audit, reproducible dataset acquisition, fresh-clone verification, GitHub Actions CI setup, documentation suite, and release readiness checks for **EngineSense — Engine Health Monitoring & Remaining Useful Life Prediction**.

---

## 1. Repository Audit Summary

- **Git History & Symlink Cleanup:**
  - Verified clean commit history (`046f48c`, `5a351ac`, `3dd1f2e`, `e32915e`, `13d4bf1`).
  - Confirmed `.agents/skills/developing-with-streamlit` (pointing to `../../../../../../opt/anaconda3/envs/enginesense/lib/python3.11/site-packages/streamlit/.agents/skills/developing-with-streamlit`) was already removed from Git tracking in `13d4bf1` and `.agents/` is ignored in `.gitignore`. No secrets or home-directory paths existed in commit `e32915e`.
- **Secret & Binary/Cache Scanning:**
  - Zero API keys, tokens, passwords, or private credentials found across tracked files.
  - Zero raw `.txt`/`.zip` datasets, `.joblib` model binaries, `__pycache__`, or `.pytest_cache` directories tracked in Git.
  - Replaced local `file:///Users/...` links in `DATASET_REPORT.md`, `PREPROCESSING_REPORT.md`, `MODEL_TRAINING_REPORT.md`, `FINAL_EVALUATION_REPORT.md`, and `DASHBOARD_REPORT.md` with portable repository-relative links.
- **Largest Tracked Files:** `notebooks/03_model_training_and_selection.ipynb` (`2.7M`), `notebooks/01_dataset_exploration.ipynb` (`1.8M`), `notebooks/04_final_evaluation_and_inference.ipynb` (`1.4M`), `reports/figures/04_representative_sensor_trends.png` (`1.1M`). All remaining files are under `650K`.

---

## 2. Reproducible Setup & Dataset Acquisition

- **Downloader (`scripts/download_dataset.py`):** Fetches official `CMAPSSData.zip` (`https://data.nasa.gov/docs/legacy/CMAPSSData.zip`) with HTTP retry + IPv4 fallback, enforces ZIP traversal safety, verifies archive and FD001 SHA-256 digests (`963b5e22...`, `3cda7109...`, `a19c8ec9...`), preserves valid existing files, and prints manual instructions if network fails without synthesizing replacement data.
- **Dependencies:** Pinned runtime/dashboard/test stack in `requirements.txt` (verified all 12 packages on PyPI), optional Jupyter notebook stack in `requirements-dev.txt`, and Conda spec in `environment.yml`. Tested on macOS Apple Silicon (`arm64`), Python `3.11.18`.
- **One-Command Workflows (`Makefile`):** `make setup-fast`, `make data`, `make train-final`, `make train-cv`, `make predict`, `make test`, `make dashboard`.

---

## 3. Fresh-Clone End-to-End Verification

Tested in an isolated temporary directory (`/tmp/EngineSense_fresh_clone`) with a clean Python `3.11` virtual environment (`/tmp/enginesense_fresh_venv`) installed strictly from `requirements.txt` (no raw data, no `.joblib` binaries, no caches, no `.agents`):

1. **Fast Unit Suite (before dataset download):** `36 passed, 3 deselected in 29.34s`.
2. **Dataset Download (`scripts/download_dataset.py`):** Downloaded, checksum-verified, and validated `train=(20631, 26)`, `test=(13096, 26)`, `rul=(100, 2)`.
3. **Final Model Recreation (`src.final_train` + `src.final_evaluate`):**
   - Refit runtime: `6.327s`, producing **bit-for-bit identical artifact SHA-256** (`4a7e189bc6e566d15093877f6b54c2f84be3b94fcad21f1c742f397afdccfaee`).
   - Official test benchmark reproduced identically: MAE `12.543`, MedianAE `9.313`, RMSE `17.172`, $R^2$ `0.829`, Mean Signed Error `+0.556`, NASA Total `517.467` (Mean `5.175`).
4. **Batch Inference (`src.predict`):** Scored `13,096` rows across `100` engines in `1.3720s` (`Healthy: 65, Watch: 16, Critical: 19`).
5. **Full Automated Suite (`pytest -v`):** **`39 passed in 6.31s`** (including `test_official_fd001_loads_cleanly_readonly`, `test_final_partition_metadata_and_batch_vs_eval_equality_readonly`, and `test_streamlit_apptest_smoke_all_six_pages` across all 6 Streamlit pages).

---

## 4. GitHub Actions CI Configuration (`.github/workflows/ci.yml`)

- **Triggers:** `push` and `pull_request` on `main`; minimal `permissions: contents: read`.
- **Job 1 (`unit-tests`):** `ubuntu-latest`, Python `3.11`, pip cache, installs `requirements.txt`, runs `36` fast fixture-based unit tests (`timeout-minutes: 10`).
- **Job 2 (`integration-tests`):** `needs: unit-tests`, downloads & verifies NASA FD001, recreates frozen `final_model.joblib` via `src.final_train` + `src.final_evaluate`, verifies `src.predict` CLI, and runs all `39` `pytest` checks (`timeout-minutes: 15`).
- *Note:* Remote GitHub Actions execution is not yet confirmed until pushed to GitHub.

---

## 5. Recommended GitHub Metadata & Licensing Options

- **Repository Name:** `EngineSense`
- **Description (`228` chars):** `End-to-end predictive maintenance & Remaining Useful Life (RUL) analytics on NASA C-MAPSS FD001: 181 causal time-series features, zero-leakage grouped CV, HistGradientBoosting, batch CLI, 39 pytest checks & Streamlit dashboard.`
- **Recommended Topics:** `predictive-maintenance`, `remaining-useful-life`, `rul-prediction`, `nasa-cmapss`, `time-series`, `machine-learning`, `scikit-learn`, `streamlit`, `industrial-analytics`, `python`
- **Licensing Guidance (Code Only — Separate from NASA Dataset):**
  - **MIT License** (recommended for portfolio visibility: permissive, simple, widely recognized) or **Apache-2.0** (adds explicit patent grant).
  - *Keep dataset terms separate:* NASA C-MAPSS data is provided by NASA Ames Prognostics Center of Excellence; raw `.txt`/`.zip` files are excluded from Git and fetched directly from NASA.

---

## 6. Remaining Limitations

- Evaluated only on macOS (`arm64`, Python `3.11.18`); `ubuntu-latest` CI workflow has not yet executed remotely on GitHub.
- `FD001` simulates a single sea-level operating regime and single HPC fault mode; outputs are point estimates without calibrated uncertainty intervals and are not validated for real aircraft maintenance.
