# EngineSense — Engine Health Monitoring & Remaining Useful Life Prediction

**EngineSense** is an end-to-end, leakage-safe predictive maintenance and Remaining Useful Life (RUL) analytics portfolio project built on the official **NASA C-MAPSS `FD001`** turbofan engine degradation dataset. It spans automated dataset acquisition, strict schema/continuity validation, engine-grouped cross-validation, 181 causal time-series features, reproducible model selection, a validated batch prediction CLI, an interactive 6-page Streamlit dashboard, automated testing, and GitHub Actions CI.

![EngineSense Fleet Overview Dashboard](docs/screenshots/fleet-overview.png)

> **Project Status & Disclaimer:** EngineSense is an **AI-assisted academic portfolio prototype** using **simulated commercial turbofan engine degradation data** (`NASA C-MAPSS FD001`, sea-level operating condition, single High-Pressure Compressor fault mode). It is **not affiliated with NASA or Rolls-Royce**, does **not** use Rolls-Royce proprietary equipment telemetry, and is **not validated for real-world aircraft maintenance or safety-critical deployment**.

---

## Project Overview

In industrial predictive maintenance, **Remaining Useful Life (RUL)** is the number of operating cycles an asset can continue running before reaching a failure threshold. Estimating RUL from multivariate sensor streams (`T24`, `T30`, `T50`, `Ps30`, `P30`, `phi`, `BPR`, etc.) enables earlier anomaly detection and maintenance planning compared to fixed-interval schedules—provided all preprocessing, feature engineering, and validation respect strict temporal causality and entity boundaries.

### Key Engineering Features
- **Leakage-Safe Engine-Grouped Validation:** `GroupShuffleSplit` (`80/20`) and `5`-fold `GroupKFold` keyed strictly on `engine_id` (zero cross-partition engine overlap), with deterministic pre-failure endpoint cutoffs.
- **181 Causal Time-Series Features:** Trailing rolling means and standard deviations (`w = 5, 10, 20`), causal lags and differences (`k = 1, 5`), and `10`-cycle causal rolling OLS slopes across `15` train-selected sensors + `cycle`, with early-cycle clamping to `cycle = 1` (verified bit-for-bit causal in unit tests).
- **27 Grouped CV Experiments & Structured Ablations:** Benchmarked Dummy, Cycle-Only Linear, Ridge Regression, Random Forest, and HistGradientBoostingRegressor; evaluated feature sets (`Exp A`), raw vs. `125`-cycle capped RUL (`Exp B`), and near-constant sensor `s6_P15` (`Exp C`).
- **Frozen Model Selection & One-Shot Test Evaluation:** Selected `HistGradientBoostingRegressor` (`learning_rate=0.08`, `max_iter=150`, `max_leaf_nodes=15`, `min_samples_leaf=30`, `l2_regularization=10.0`, `RUL_capped=125`) strictly from CV before refitting on all `100` official training engines.
- **Trusted Batch Prediction & Interactive Dashboard:** Validated `.txt`/`.csv` inference CLI (`src/predict.py`), 6-page Streamlit dashboard (`app/streamlit_app.py`), and `39` automated `pytest` checks.

---

## Model Performance (Official NASA `test_FD001.txt`, `n = 100` Endpoints)

All final models below were refitted on all `100` official training engines (`20,631` rows) and evaluated once against uncapped official `RUL_FD001.txt` with consistent non-negative clipping ($\ge 0$ cycles):

| Model | Target Mode | MAE (cyc) | Median AE | RMSE (cyc) | $R^2$ | Mean Signed Error | NASA Mean Penalty | Relative MAE Reduction |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Dummy Median Baseline** | `RUL_raw` | 39.080 | 29.500 | 49.820 | -0.437 | +27.480 | 1,665.705 | — |
| **Cycle-Only Linear Baseline** | `RUL_raw` | 33.458 | 31.300 | 39.310 | 0.105 | +16.330 | 172.397 | — |
| **Final `HistGradientBoosting`** | `RUL_capped (125)` | **12.543** | **9.313** | **17.172** | **0.829** | **+0.556** | **5.175** | **67.90%** vs. Dummy / **62.51%** vs. Cycle-Only |

*Note: `67.90%` and `62.51%` denote **relative MAE reductions** on the official `FD001` test endpoints—not classification accuracy or real-world financial savings. On engines within `0–30` cycles of failure (`n = 25`), official test MAE is **6.493 cycles** (Median AE **3.671**).*

---

## Architecture

```mermaid
flowchart LR
    A["NASA C-MAPSS FD001\n(train / test / RUL)"] --> B["Ingestion & Validation\n(src/data_loader.py, validation.py)"]
    B --> C["Causal Feature Engineering\n(181 trailing rolling/lag/diff/slope)"]
    C --> D["Train-Fitted Preprocessing\n(SensorSelector + SimpleImputer)"]
    D --> E["Grouped Model Selection\n(5-fold GroupKFold, 27 CV runs)"]
    E --> F["Frozen Final Model\n(100-engine refit, cap=125)"]
    F --> G["Batch CLI (src/predict.py)\n& Streamlit Dashboard (app/)"]
```

---

## Dataset

- **Official Source:** NASA Open Data Portal — [CMAPSS Jet Engine Simulated Data](https://data.nasa.gov/dataset/cmapss-jet-engine-simulated-data) (`FD001` subset; archive `CMAPSSData.zip` SHA-256 `74bef434...`).
- **Dimensions:** `train_FD001.txt` (`20,631` rows, `100` run-to-failure engines), `test_FD001.txt` (`13,096` rows, `100` separate truncated engines), `RUL_FD001.txt` (`100` ground-truth remaining-cycle labels).
- **Schema (`26` columns):** `engine_id`, `cycle`, `op_setting_1..3`, and `21` physical sensor channels (`s1_T2` through `s21_W32`, documented in [src/schema.py](src/schema.py) per Saxena et al., PHM08).
- **Target Definition:** Raw RUL is `max_cycle - cycle`; training uses piecewise-capped `min(RUL_raw, 125)` while test evaluation uses uncapped `RUL_FD001.txt`.
- **Provenance & Checksums:** Recorded in [data/raw/PROVENANCE.md](data/raw/PROVENANCE.md); raw archives/text files remain gitignored and are fetched via `scripts/download_dataset.py`.

---

## Dashboard Screenshots

| Fleet Overview | Individual Engine Analysis |
| :---: | :---: |
| ![Fleet Overview](docs/screenshots/fleet-overview.png) | ![Individual Engine Analysis](docs/screenshots/engine-analysis.png) |
| **Sensor Analytics** | **Model Evaluation** |
| ![Sensor Analytics](docs/screenshots/sensor-analytics.png) | ![Model Evaluation](docs/screenshots/model-evaluation.png) |
| **Batch Prediction** | **Mobile Overview (`390×844`)** |
| ![Batch Prediction](docs/screenshots/batch-prediction.png) | ![Mobile Overview](docs/screenshots/mobile-overview.png) |

---

## Installation and Quick Start

Tested locally on **macOS (Apple Silicon `arm64`)** with **Python 3.11.18** and **Conda `24.11.3`**.

```bash
# 1. Clone the repository and enter the directory
git clone https://github.com/<your-username>/EngineSense.git
cd EngineSense

# 2. Create and activate the isolated Python 3.11 environment (Conda or pip)
conda env create -f environment.yml
conda activate enginesense
# Alternative with pip (Python 3.11):
# python3.11 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt

# 3. Fast one-command setup: download FD001, refit frozen model, evaluate, batch predict & test
make setup-fast

# 4. Launch the interactive Streamlit dashboard (http://localhost:8501)
python -m streamlit run app/streamlit_app.py
```

### Batch Inference CLI
```bash
python -m src.predict \
  --input data/raw/test_FD001.txt \
  --model models/final_model.joblib \
  --output reports/batch_predictions.csv
```

---

## Reproducibility

- **Dataset Checksums:** `scripts/download_dataset.py` enforces ZIP traversal safety and verifies exact SHA-256 digests (`train_FD001.txt`: `963b5e22...`, `test_FD001.txt`: `3cda7109...`, `RUL_FD001.txt`: `a19c8ec9...`).
- **Frozen Configuration:** All hyperparameters (`random_seed: 42`), rolling windows (`[5, 10, 20]`), lags/diffs (`[1, 5]`), slope window (`10`), target cap (`125`), and health thresholds (`<=30` Critical, `<=60` Watch) live in [config/pipeline_config.yaml](config/pipeline_config.yaml) and [config/model_config.yaml](config/model_config.yaml).
- **Full Pipeline Recreation:**
  - Fast frozen refit + evaluation (`~8s`): `make train-final` (`python -m src.final_train && python -m src.final_evaluate`)
  - Full 27-experiment CV selection (`~7m`): `make train-cv` (`python -m src.prepare_data && python -m src.train`)
  - Notebook execution extras: `pip install -r requirements-dev.txt`

---

## Testing and CI

- **Local Automated Suite:** `python -m pytest -v` (`39 passed` locally, covering schema/continuity validation, RUL targets, engine-group splits, causal future-perturbation invariance, NASA scoring, artifact reload parity, dataset downloader ZIP safety, and Streamlit `AppTest` across all 6 pages).
- **GitHub Actions CI ([.github/workflows/ci.yml](.github/workflows/ci.yml)):** Runs on `ubuntu-latest` (Python `3.11`) with two jobs:
  1. `unit-tests`: fast fixture-only `pytest` suite (`36` tests, no raw dataset or binary artifacts needed).
  2. `integration-tests`: downloads & checksum-verifies `FD001`, recreates `models/final_model.joblib` (`src.final_train` + `src.final_evaluate`), verifies `src.predict` CLI, and runs the full `pytest` suite.

---

## Project Structure

```text
EngineSense/
├── .github/workflows/ci.yml      # Two-stage GitHub Actions CI workflow
├── .streamlit/config.toml        # Industrial navy/slate Streamlit theme
├── app/                          # 6-page interactive Streamlit dashboard & services
├── config/                       # YAML pipeline & frozen model configurations
├── data/                         # Provenance, split metadata & gitignored raw FD001 files
├── docs/screenshots/             # Desktop (1440x900) & mobile (390x844) UI captures
├── models/                       # JSON model metadata & gitignored .joblib artifacts
├── notebooks/                    # 4 executed exploratory, preprocessing, CV & eval notebooks
├── reports/                      # Measured CSV/JSON benchmarks & 25 analytical figures
├── scripts/download_dataset.py   # Checksum-verified official NASA FD001 downloader
├── src/                          # Modular data, feature, training, evaluation & inference code
├── tests/                        # Automated pytest unit, causality, release & UI tests
├── Makefile                      # Reproducible setup, training, testing & dashboard commands
├── MODEL_CARD.md                 # Model capabilities, benchmarks & safety constraints
├── DEMO_SCRIPT.md                # 90-second portfolio walkthrough
├── INTERVIEW_GUIDE.md            # 22 project-specific technical Q&As
├── environment.yml               # Conda environment specification
├── requirements.txt              # Pinned runtime, dashboard & test dependencies
└── requirements-dev.txt          # Optional Jupyter notebook execution dependencies
```

---

## Limitations

- **Single Operating Condition & Fault Mode:** `FD001` simulates sea-level operation and High-Pressure Compressor degradation only; multi-regime assets (`FD002`/`FD004` or field equipment) require operating-regime normalization.
- **Capped-Target Ceiling (`125` cycles):** Suppresses healthy early-life variance (`6.493` MAE near failure) but causes `-9.927` cycle mean underestimation when true remaining life exceeds `100` cycles.
- **Late-Prediction Rate (`59%`):** Official test predictions have `+0.556` cycle mean signed error with `59%` positive (late) errors; asymmetric loss calibration is left for future work.
- **Point Estimates Only:** Outputs do not include calibrated prediction intervals or failure probabilities.
- **Not Certified for Operational Maintenance:** Neither validated for real aircraft maintenance nor affiliated with NASA or Rolls-Royce.

---

## Documentation Index

- [ARCHITECTURE.md](ARCHITECTURE.md) | [MODEL_CARD.md](MODEL_CARD.md) | [DEMO_SCRIPT.md](DEMO_SCRIPT.md) | [INTERVIEW_GUIDE.md](INTERVIEW_GUIDE.md)
- [DATASET_REPORT.md](DATASET_REPORT.md) | [PREPROCESSING_REPORT.md](PREPROCESSING_REPORT.md) | [MODEL_TRAINING_REPORT.md](MODEL_TRAINING_REPORT.md) | [FINAL_EVALUATION_REPORT.md](FINAL_EVALUATION_REPORT.md) | [DASHBOARD_REPORT.md](DASHBOARD_REPORT.md)
