# EngineSense — Phase 5 Dashboard Report

> **Scope & Safety Notice:** The EngineSense Streamlit application is an interactive academic portfolio prototype for inspecting **NASA C-MAPSS `FD001`** simulated turbofan degradation results and running validated local batch inference. It is **not** affiliated with Rolls-Royce or NASA and is **not** validated for real-world maintenance or safety-critical decisions.

---

## 1. Application Architecture

```text
EngineSense/
├── .streamlit/config.toml        # Navy/slate light theme & minimal toolbar config
├── app/
│   ├── streamlit_app.py          # Main entrypoint, page config, sidebar navigation
│   ├── components.py             # Custom CSS, KPI cards, category badges & banners
│   ├── data_service.py           # Cached artifact/report loaders, replay & upload validation
│   ├── charts.py                 # Interactive Altair chart builders
│   └── views/
│       ├── fleet_overview.py     # Fleet KPIs, what-if thresholds, filters & CSV download
│       ├── engine_analysis.py    # Causal historical cycle replay & sensor timeline
│       ├── sensor_analytics.py   # Physical units, rolling stats, slopes & heatmap
│       ├── model_evaluation.py   # 5-fold CV, 20-engine holdout & 100-engine test benchmark
│       ├── batch_prediction.py   # .txt/.csv upload validation, inference & CSV/JSON export
│       └── methodology.py        # Pipeline architecture, scope & safety disclosures
└── docs/screenshots/             # Verified desktop (1440x900) & mobile (390x844) captures
```

All inference, feature generation, and schema validation reuse `src/predict.py`, `src/features.py`, `src/data_loader.py`, `src/validation.py`, and `src/schema.py` directly without duplicating production logic or retraining models on startup.

---

## 2. Implemented Pages & Data Sources

| Page | Primary Data Sources | Key Capabilities |
| :--- | :--- | :--- |
| **Fleet Overview** | `reports/final_test_predictions.csv`, `reports/final_test_metrics.json` | Computed KPIs (`100` engines, `13,096` records, `65` Healthy / `16` Watch / `19` Critical, Mean `76.1`, Median `88.9`, Min `5.3`), exploratory what-if thresholds, filters, CSV export |
| **Individual Engine Analysis** | `models/final_model.joblib`, `data/raw/test_FD001.txt`, `RUL_FD001.txt` *(retrospective expander only)* | Engine selector, causal replay cycle slider (`1..latest_cycle` truncating strictly before inference), sensor history, retrospective ground-truth toggle |
| **Sensor Analytics** | `data/raw/test_FD001.txt`, `src/schema.py` | Physical sensor metadata & units, causal rolling mean/std (`5, 10, 20`), lags/diffs (`1, 5`), 10-cycle OLS slope, raw vs. z-score cross-engine comparison, correlation heatmap |
| **Model Evaluation** | `reports/model_comparison.csv`, `cv_fold_results.csv`, `ablation_results.csv`, `validation_*`, `final_*`, `feature_importance.csv`, `sensor_importance.csv` | Partition-separated CV (`80`), holdout (`20`), and official test (`100`) benchmarks, dynamic `67.90%` & `62.51%` MAE reductions, RUL-band errors, feature/sensor importance |
| **Batch Prediction** | `models/final_model.joblib`, user `.txt`/`.csv` upload | Example CSV download, strict schema/continuity/size validation (`<=10 MB`, `<=100k` rows), target-column & binary-artifact rejection, explicit run button, CSV/JSON download |
| **Methodology & Project Info** | Static architecture & documented pipeline specs | System architecture diagram, target/feature/modeling design, known limitations, academic & safety disclaimers |

---

## 3. Startup & Testing Results

- **Launch Command:** `python -m streamlit run app/streamlit_app.py` (default URL `http://localhost:8501`)
- **Automated `pytest` Suite (`tests/test_dashboard.py` + Phases 2–4):** `36 passed, 0 failed` (covering KPI math, filtering, what-if threshold validation, historical replay causality, upload validation/rejection, missing-artifact graceful degradation, and `AppTest` smoke navigation across all 6 pages).

---

## 4. Browser Verification & Screenshots

Verified live in headless Chromium at **1440×900 (desktop)** and **390×844 (mobile)** with **0 browser console errors**, **0 Streamlit exceptions**, and **0 horizontal page overflow**:

- Tested Fleet Overview category filtering, what-if threshold expander, and sidebar code badge contrast.
- Tested Individual Engine Analysis cycle replay slider (Engine 3 replayed at cycle `85`: Predicted RUL `114.5 cyc`, Healthy, truncated strictly at cycle 85) and retrospective ground-truth expander.
- Tested Sensor Analytics sensor switching (`s11_Ps30` `psia` $\leftrightarrow$ `s4_T50` `°R`), z-score scale toggle, and correlation heatmap.
- Tested Model Evaluation across all 3 tabs (`A. 5-Fold CV`, `B. Held-Out`, `C. Official Test`).
- Tested Batch Prediction malformed upload rejection (`malformed_sample.csv` containing `RUL_raw` rejected cleanly), valid upload (`valid_sample.csv`: `157` rows, `2` engines scored in `0.0537s`), and CSV download (`enginesense_batch_predictions.csv`).
- Tested Methodology disclaimers & architecture diagram, plus collapsed-sidebar Mobile Overview (`390×844`).

**Saved Screenshots (`docs/screenshots/`):**
- [fleet-overview.png](file:///Users/kalyankarthik/Desktop/EngineSense/docs/screenshots/fleet-overview.png)
- [engine-analysis.png](file:///Users/kalyankarthik/Desktop/EngineSense/docs/screenshots/engine-analysis.png)
- [sensor-analytics.png](file:///Users/kalyankarthik/Desktop/EngineSense/docs/screenshots/sensor-analytics.png)
- [model-evaluation.png](file:///Users/kalyankarthik/Desktop/EngineSense/docs/screenshots/model-evaluation.png)
- [batch-prediction.png](file:///Users/kalyankarthik/Desktop/EngineSense/docs/screenshots/batch-prediction.png)
- [mobile-overview.png](file:///Users/kalyankarthik/Desktop/EngineSense/docs/screenshots/mobile-overview.png)

---

## 5. Batch Upload Schema & Performance Observations

- **Accepted Inputs:** Whitespace-delimited C-MAPSS `.txt` (26 columns, no header) or `.csv` with the exact 26 columns (`engine_id`, `cycle`, `op_setting_1..3`, `s1_T2..s21_W32`), complete histories starting at `cycle = 1`, contiguous cycles per engine, and zero target columns.
- **Caching & Latency:** Trusted model artifact (`load_cached_final_model` via `@st.cache_resource`) and immutable reports/datasets (`@st.cache_data`) load once per server process; user uploads are never cached globally. Two-engine batch scoring ran in `0.0537s` live in the browser.

---

## 6. Known Limitations

1. Inference views (`Individual Engine Analysis` and `Batch Prediction`) require `models/final_model.joblib` on disk; if missing, report-only views remain usable and the UI prompts to run `python -m src.final_train && python -m src.final_evaluate`.
2. Predictions are deterministic point estimates from a single-regime turbofan simulation (`FD001`) without calibrated uncertainty intervals.
