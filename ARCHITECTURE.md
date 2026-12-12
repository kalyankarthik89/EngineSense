# EngineSense — System Architecture

> **Domain Disclaimer:** EngineSense is developed and validated on the **NASA C-MAPSS (Commercial Modular Aero-Propulsion System Simulation) FD001** dataset, which represents **simulated turbofan engine run-to-failure degradation** under sea-level operating conditions and a single fault mode (High-Pressure Compressor degradation). It does **not** contain proprietary Rolls-Royce diesel engine, marine, or emission-reduction equipment telemetry. However, the prognostics methodology—causal time-series feature engineering, engine-level validation splitting, RUL modeling, and condition monitoring—transfers directly to industrial rotating and reciprocating machinery.

---

## 1. Architectural Goals

1. **Zero Data Leakage:** Enforce strict temporal and entity boundaries from raw ingestion through final evaluation.
2. **Reproducibility:** Pin environment dependencies, fix random seeds across splits and estimators, and record dataset provenance.
3. **Interpretability & Simplicity:** Favor well-understood classical tabular/time-series models (Linear/Ridge baseline, Random Forest, Gradient Boosting) over unnecessary deep learning.
4. **Modularity & Testability:** Separate exploratory notebooks from production-style Python modules under `src/` covered by `pytest` unit tests.
5. **Operational Readiness:** Support both offline model evaluation and automated batch scoring / interactive monitoring via Streamlit.

---

## 2. Repository Structure

```text
EngineSense/
├── .github/workflows/ci.yml  # Two-stage GitHub Actions CI workflow
├── .streamlit/               # Streamlit navy/slate theme & minimal toolbar config
├── app/                      # Streamlit monitoring & batch prediction UI
│   ├── streamlit_app.py      # Main multipage dashboard entrypoint
│   ├── components.py         # Industrial KPI cards, CSS & disclaimer banners
│   ├── data_service.py       # Cached artifact/report loaders, replay & upload checks
│   ├── charts.py             # Interactive Altair charts
│   └── views/                # 6 modular page views (Fleet, Engine, Sensor, Eval, Batch, Info)
├── config/                   # Pipeline & model configs (pipeline_config.yaml, model_config.yaml)
├── data/
│   ├── raw/                  # Immutable NASA C-MAPSS FD001 text files + provenance
│   └── processed/            # Reproducible split metadata (split_metadata.json)
├── docs/screenshots/         # Portfolio dashboard screenshots (desktop & mobile)
├── models/                   # Development (80-eng) & final (100-eng) artifacts + metadata
├── notebooks/                # Exploratory, preprocessing, modeling & evaluation notebooks
├── reports/
│   ├── figures/              # Generated exploratory, diagnostic & official test charts
│   └── *.csv / *.json        # CV, ablation, held-out, official test & batch reports
├── scripts/
│   └── download_dataset.py   # Checksum-verified official NASA FD001 downloader
├── src/                      # Reusable, tested Python package modules
│   ├── schema.py             # Canonical 26-column FD001 schema & sensor metadata
│   ├── config.py             # YAML configuration loader & root path resolver
│   ├── data_loader.py        # Validated C-MAPSS trajectory & RUL loaders
│   ├── validation.py         # Data integrity, continuity & RUL alignment checks
│   ├── targets.py            # Raw & piecewise-capped RUL target computation
│   ├── splitting.py          # Engine-level GroupShuffleSplit & GroupKFold utilities
│   ├── validation_protocol.py# Deterministic pre-failure endpoint cutoff protocol
│   ├── features.py           # Strictly causal rolling, lag, diff & slope features
│   ├── preprocessing.py      # Train-fitted sensor selector, imputer & scaler pipeline
│   ├── prepare_data.py       # End-to-end Phase 2 preparation verification script
│   ├── metrics.py            # Regression metrics & overflow-safe NASA PHM score
│   ├── models.py             # Reproducible model registry & sklearn Pipeline builder
│   ├── evaluate.py           # Endpoint evaluation, interpretability & Phase 3 charts
│   ├── train.py              # Staged CV benchmark, ablations, selection & dev save
│   ├── final_train.py        # Final 100-engine refit of frozen model & baselines
│   ├── final_evaluate.py     # One-shot official test evaluation & Phase 4 charts
│   └── predict.py            # Trusted inference module, health tiers & batch CLI
├── tests/                    # Automated pytest unit, causality, modeling, inference & UI tests
├── ARCHITECTURE.md           # System design and leakage-prevention specification
├── DASHBOARD_REPORT.md       # Phase 5 Streamlit dashboard & browser QA report
├── DATASET_REPORT.md         # Empirical findings from FD001 exploration
├── DEMO_SCRIPT.md            # 90-second portfolio demonstration walkthrough
├── FINAL_EVALUATION_REPORT.md# Phase 4 official test evaluation & inference report
├── INTERVIEW_GUIDE.md        # 22 project-specific technical interview Q&As
├── MODEL_CARD.md             # Model details, benchmarks & safety constraints
├── MODEL_TRAINING_REPORT.md  # Phase 3 CV, ablations & held-out validation report
├── Makefile                  # One-command setup, training, testing & dashboard targets
├── PREPROCESSING_REPORT.md   # Phase 2 feature engineering & split documentation
├── README.md                 # Portfolio overview, metrics, screenshots & setup guide
├── RELEASE_REPORT.md         # Phase 6 audit, fresh-clone & CI verification report
├── ROADMAP.md                # Phased project execution plan
├── environment.yml           # Conda environment specification
├── requirements.txt          # Pinned runtime, dashboard & test dependencies
└── requirements-dev.txt      # Optional Jupyter notebook execution dependencies
```

---

## 3. End-to-End Pipeline Data Flow

```text
[Raw FD001 Files]
  ├── train_FD001.txt  (run-to-failure trajectories)
  ├── test_FD001.txt   (truncated trajectories)
  └── RUL_FD001.txt    (remaining cycles after last test cycle)
         │
         ▼
1. Ingestion & Schema Validation (src/)
   - Assign 26 documented column names (engine_id, cycle, 3 settings, 21 sensors)
   - Verify data types, monotonic cycle ordering per engine, no duplicates/NaNs
         │
         ▼
2. RUL Target Computation (Training Set Only for Selection)
   - RUL(t) = max_cycle(engine_id) - cycle(t)
   - Optional piecewise-linear RUL capping (e.g., upper cap at 125–130 cycles)
     to reflect constant healthy baseline prior to fault onset (evaluated in Phase 2+)
         │
         ▼
3. Engine-Level Train / Validation Split (Group Split)
   - Split strictly by `engine_id` (e.g., GroupShuffleSplit / GroupKFold)
   - Never random row-level splitting (prevents same-engine trajectory leakage)
   - Keep `test_FD001.txt` completely isolated during feature selection & tuning
         │
         ▼
4. Causal Time-Series Feature Engineering (src/features.py)
   - Computed strictly within each `engine_id` ordered ascending by `cycle`
   - Only current and historical measurements used (t, t-1, ..., t-w+1)
   - Rolling mean & std (w=5, 10, 20), lags (1, 5), diffs (1, 5), OLS slope (w=10)
   - Early-cycle lags clamped to engine's own cycle=1 reading (`causal_initial_clamp`)
         │
         ▼
5. Leakage-Safe Preprocessing (src/preprocessing.py)
   - TrainFittedSensorSelector fit ONLY on fitting fold (drops constant sensors;
     supports configurable ablation for near-constant discrete sensor s6_P15)
   - Train-fitted median SimpleImputer + optional StandardScaler (scaled for linear
     models, unscaled for tree ensembles) with deterministic feature ordering
         │
         ▼
6. Model Training, Comparison & Endpoint Validation (src/train.py, src/evaluate.py)
   - Baselines: Dummy (median/mean) & Cycle-Only Linear Regression
   - Regularized & Ensemble Models: Ridge, Random Forest, HistGradientBoosting
   - Staged CV & Ablations: Feature modes, Raw vs. Capped (125) RUL, Near-constant sensor
   - Metrics: MAE, RMSE, R², signed error & NASA PHM asymmetric score on 5-fold GroupKFold
   - Frozen selection evaluated once on 20 held-out endpoints & serialized to models/
         │
         ▼
7. Final Refit, Official Test Evaluation & Batch Inference (src/final_train.py, src/final_evaluate.py, src/predict.py)
   - Refit frozen model & baselines on all 100 official training engines (`final_model.joblib`)
   - Evaluate once on untouched `test_FD001.txt` vs `RUL_FD001.txt` (100 endpoints)
   - Label-free batch & single-engine inference CLI supporting .txt and .csv with
     trusted artifact loading and demonstration health-status thresholds
         │
         ▼
8. Interactive Dashboard & Portfolio Presentation (app/streamlit_app.py)
   - 6-page industrial Streamlit UI (Fleet Overview, Engine Replay, Sensor Analytics,
     Model Evaluation, Batch Prediction Upload, Methodology & Disclosures)
   - Reuses src/predict.py & cached reports without retraining on startup
```

---

## 4. Leakage-Prevention Guardrails

| Risk | Mitigation in EngineSense |
| :--- | :--- |
| **Trajectory Leakage** | Splitting rows randomly puts cycle 100 in train and cycle 101 of the same engine in validation. **Rule:** Always split by `engine_id`. |
| **Look-Ahead Feature Leakage** | Centered rolling windows or backward shifts (`shift(-1)`) leak future wear into earlier cycles. **Rule:** All rolling/lag features use strictly causal windows (`center=False`, positive lag shifts). |
| **Preprocessing / Selection Leakage** | Dropping constant sensors or fitting scalers on the full dataset leaks validation/test statistics. **Rule:** Fit all selectors and scalers inside the training split only. |
| **Test-Set Contamination** | Tuning hyperparameters or selecting features using `test_FD001.txt` invalidates generalization estimates. **Rule:** `test_FD001.txt` is reserved exclusively for final one-shot evaluation. |
| **Target Leakage at Inference** | At prediction time, only sensor readings up to the current observed cycle are available (never `max_cycle` of an active engine). **Rule:** Feature pipeline requires only historical inputs up to `t`. |

---

## 5. Technology Stack & Constraints

- **Runtime:** Python 3.11 in an isolated Conda environment (`enginesense`) on Apple Silicon (`arm64`).
- **Core Libraries:** `numpy`, `pandas`, `scipy`, `scikit-learn`, `matplotlib`, `seaborn`, `joblib`, `streamlit`, `pytest`.
- **Modeling Philosophy:** Prioritize interpretable, fast-training tabular/time-series models and domain-grounded feature engineering over deep neural networks.
- **Optional MATLAB Extension:** MATLAB analytical helper functions (e.g., signal smoothing or trend diagnostics) may be added in a later phase only if a licensed MATLAB runtime is available to execute and verify them directly.
