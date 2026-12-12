# EngineSense — Engine Health Monitoring & Remaining Useful Life Prediction

**EngineSense** is an end-to-end, leakage-safe predictive maintenance and Remaining Useful Life (RUL) analytics project built on the official **NASA C-MAPSS `FD001`** turbofan engine degradation dataset. It spans validated data ingestion, engine-grouped cross-validation, strictly causal time-series feature engineering, interpretable gradient-boosted regression, a batch inference CLI, automated tests, and an interactive Streamlit dashboard.

> **Domain & Safety Disclaimer:** EngineSense is an **AI-assisted academic portfolio prototype** evaluated on **simulated commercial turbofan degradation data** (`FD001`: single sea-level operating condition, single High-Pressure Compressor fault mode). It is **not** affiliated with Rolls-Royce or NASA, does **not** use Rolls-Royce proprietary diesel or emission-reduction equipment telemetry, and is **not** validated for real-world aircraft maintenance or safety-critical deployment.

---

## Technical Highlights

- **Zero-Leakage Engineering:** Engine-ID `GroupShuffleSplit` (`80/20`) and `5`-fold `GroupKFold`; train-only constant-sensor filtering and imputation; strictly trailing causal rolling, lag, difference, and OLS-slope features (`181` predictors).
- **Rigorous Benchmark Progression:** `27` grouped CV experiments comparing Dummy, Cycle-Only Linear, Ridge Regression, Random Forest, and HistGradientBoostingRegressor, plus structured ablations on feature sets, piecewise target capping (`125` cycles), and near-constant sensor `s6_P15`.
- **Production-Style Inference & UI:** Trusted local pipeline loading, strict `.txt`/`.csv` schema & cycle-continuity validation without target labels, CSV/JSON batch CLI (`src.predict`), `36` automated `pytest` tests (including causality & Streamlit `AppTest`), and a 6-page industrial Streamlit dashboard.

---

## Measured Model Results

| Evaluation Partition | Model | MAE (cyc) | RMSE (cyc) | $R^2$ | Mean Signed Error | NASA Mean Penalty |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| **5-Fold Grouped CV** (`80` OOF endpoints) | `HistGradientBoosting` (`cap=125`) | 20.344 | 26.640 | 0.449 | +2.050 | 62.457 |
| **Held-Out Validation** (`20` endpoints) | `HistGradientBoosting` (`cap=125`) | 19.448 | 24.011 | 0.295 | +7.104 | 13.990 |
| **Official Test (`test_FD001.txt`)** (`100` endpoints) | **Dummy Median** (`100`-eng, raw) | 39.080 | 49.820 | -0.437 | +27.480 | 1,665.705 |
| **Official Test (`test_FD001.txt`)** (`100` endpoints) | **Cycle-Only Linear** (`100`-eng, raw) | 33.458 | 39.310 | 0.105 | +16.330 | 172.397 |
| **Official Test (`test_FD001.txt`)** (`100` endpoints) | **Final `HistGradientBoosting` (`cap=125`)** | **12.543** | **17.172** | **0.829** | **+0.556** | **5.175** |

- **Official Test Relative MAE Reductions:** **`67.90%`** vs. Dummy Median baseline and **`62.51%`** vs. Cycle-Only Linear baseline.
- **Near-Failure Accuracy (`0–30` actual RUL, `n = 25`):** **`6.493`** MAE (`3.671` MedianAE).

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

## Local Setup & Usage

### 1. Create Isolated Conda Environment
```bash
conda env create -f environment.yml
conda activate enginesense
```

### 2. Obtain Official NASA C-MAPSS `FD001` Dataset
Download `CMAPSSData.zip` from NASA's Open Data Portal (`https://data.nasa.gov/dataset/cmapss-jet-engine-simulated-data`, direct archive `https://data.nasa.gov/docs/legacy/CMAPSSData.zip`) and extract `train_FD001.txt`, `test_FD001.txt`, and `RUL_FD001.txt` into `data/raw/`. Checksums are documented in [data/raw/PROVENANCE.md](data/raw/PROVENANCE.md).

### 3. Recreate Preparation, CV Selection & Final Model Artifacts
```bash
python -m src.prepare_data
python -m src.train
python -m src.final_train
python -m src.final_evaluate
```

### 4. Run Batch Prediction CLI
```bash
python -m src.predict \
  --input data/raw/test_FD001.txt \
  --model models/final_model.joblib \
  --output reports/batch_predictions.csv
```

### 5. Launch Interactive Streamlit Dashboard
```bash
python -m streamlit run app/streamlit_app.py
```

### 6. Run Automated Tests
```bash
python -m pytest -v
```
