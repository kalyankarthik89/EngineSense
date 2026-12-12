# EngineSense — Final Official Test Evaluation & Inference Report

> **Academic & Safety Disclaimer:** **EngineSense** is an AI-assisted academic portfolio prototype. It is evaluated on the **NASA C-MAPSS `FD001`** dataset, which contains **simulated commercial turbofan engine degradation** under **one operating condition (sea level)** and **one fault mode (High-Pressure Compressor degradation)**. It is **not** Rolls-Royce proprietary diesel or emission-reduction equipment telemetry, and the model is **not** validated for real-world aircraft maintenance, fleet dispatch, or safety-critical deployment.

---

## 1. Frozen Model Configuration & Artifact Recreation

Following Phase 3 grouped cross-validation selection (frozen prior to touching any official test data), the exact winning configuration was refitted on all `100` official training engines (`20,631` rows) of `train_FD001.txt`:

- **Selected Model:** `hgb_lr008_it150_l15_reg10__capped125`
- **Estimator:** `HistGradientBoostingRegressor(learning_rate=0.08, max_iter=150, max_leaf_nodes=15, min_samples_leaf=30, l2_regularization=10.0, random_state=42)`
- **Training Target:** `RUL_capped` (`cap = 125` cycles); **Evaluation Reference:** uncapped official `RUL_FD001.txt`
- **Features (`181` total, unscaled):** `cycle` + `15` train-selected sensors (`s2_T24`, `s3_T30`, `s4_T50`, `s6_P15`, `s7_P30`, `s8_Nf`, `s9_Nc`, `s11_Ps30`, `s12_phi`, `s13_NRf`, `s14_NRc`, `s15_BPR`, `s17_htBleed`, `s20_W31`, `s21_W32`) × `12` causal features (`current`, trailing rolling `mean` & `std` for `w ∈ {5, 10, 20}`, causal `lag_1`, `lag_5`, `diff_1`, `diff_5`, and `10`-cycle causal rolling OLS `slope`). The `6` constant sensors (`s1_T2`, `s5_P2`, `s10_epr`, `s16_farB`, `s18_Nf_dmd`, `s19_PCNfR_dmd`) were excluded by `TrainFittedSensorSelector`.
- **Postprocessing:** Predictions clipped at `>= 0.0` cycles across the final model and both baselines.
- **Development Artifact Preserved:** [models/selected_model.joblib](file:///Users/kalyankarthik/Desktop/EngineSense/models/selected_model.joblib) (`80`-engine CV model) remains untouched.
- **Final Artifact:** [models/final_model.joblib](file:///Users/kalyankarthik/Desktop/EngineSense/models/final_model.joblib) (`SHA-256: 4a7e189bc6e566d15093877f6b54c2f84be3b94fcad21f1c742f397afdccfaee`) and [models/final_model_metadata.json](file:///Users/kalyankarthik/Desktop/EngineSense/models/final_model_metadata.json).

### Recreating Final Artifacts from Raw Data
```bash
python -m src.final_train
python -m src.final_evaluate
python -m src.predict --input data/raw/test_FD001.txt --model models/final_model.joblib --output reports/batch_predictions.csv
```

---

## 2. Official Test-Set Methodology (`n = 100` Engines)

- **Inputs:** `test_FD001.txt` (`13,096` rows across `100` separate test engines) and `RUL_FD001.txt` (`100` uncapped remaining-cycle labels).
- **Zero Test Leakage:** Preprocessing was **not** refitted on test data. Causal features were computed strictly within each test engine's observed history up to its last observed cycle (`latest_cycle`), extracting one endpoint prediction per engine aligned 1-to-1 by `engine_id`.

---

## 3. Official Uncapped Test Metrics & Baseline Comparison

| Model (All Refitted on 100 Train Engines) | MAE | MedianAE | RMSE | $R^2$ | Mean Signed Error | NASA Total | NASA Mean | Final MAE Reduction |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Dummy Median** (`RUL_raw`, clipped $\ge 0$) | 39.080 | 29.500 | 49.820 | -0.437 | +27.480 | 166,570.543 | 1,665.705 | 67.90% |
| **Cycle-Only Linear** (`RUL_raw`, clipped $\ge 0$) | 33.458 | 31.300 | 39.310 | 0.105 | +16.330 | 17,239.683 | 172.397 | 62.51% |
| **`hgb_lr008_it150_l15_reg10__capped125` (Final)** | **12.543** | **9.313** | **17.172** | **0.829** | **+0.556** | **517.467** | **5.175** | — |

- **Overestimation vs. Underestimation (`n = 100`):** `59.0%` late (`d > 0`), `41.0%` early (`d < 0`), `0.0%` exact.
- **Secondary Capped-125 Reference Metrics (Separated):** MAE `11.473`, MedianAE `8.138`, RMSE `16.048`, $R^2$ `0.840`, Mean Signed Error `+1.626`, NASA Total `470.245` (Mean `4.702`).
- **Cross-Phase Comparison Context (Separate Splits):**
  - 5-Fold CV (`80` engines, OOF endpoints): MAE `20.344`, RMSE `26.640`, $R^2$ `0.449`.
  - Held-Out Validation (`20` engines): MAE `19.448`, RMSE `24.011`, $R^2$ `0.295`.
  - Official Test (`100` engines, `100`-engine refit): MAE `12.543`, RMSE `17.172`, $R^2$ `0.829`.

---

## 4. Error Distribution, Bias & True-RUL Range Breakdown

| Actual RUL Range | Engines ($n$) | MAE | MedianAE | RMSE | Mean Signed Error | Overestimation Rate | NASA Mean |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `0-30 cycles` | 25 | 6.493 | 3.671 | 10.391 | +3.874 | 68.0% | 2.227 |
| `31-60 cycles` | 14 | 10.854 | 8.104 | 14.595 | +7.943 | 71.4% | 4.358 |
| `61-100 cycles` | 28 | 13.669 | 9.675 | 17.486 | +6.256 | 67.9% | 5.688 |
| `>100 cycles` | 33 | 16.889 | 15.012 | 21.494 | -9.927 | 39.4% | 7.318 |

- **End-of-Life Precision:** Near failure (`0-30` cycles, `n=25`), MAE is **`6.493`** cycles (MedianAE `3.671`).
- **Bias Pattern & Capped-Target Limitation:** Whereas held-out validation (`n=20`) showed `+7.104` cycle mean signed error (`70%` overestimation), the larger `100`-engine official test set shows near-zero overall bias (`+0.556` cycles, `59%` overestimation) because moderate late predictions in the `0–100` RUL bands (`+3.87` to `+7.94`) are balanced by `-9.927` cycle underestimation on engines with `actual_rul > 100` (`n=33`), where the `125`-cycle training cap prevents predictions above `~125`.
- **Largest Errors:** Engine `45` (`actual=114`, `pred=57.07`, error `-56.93`, NASA `78.76`), Engine `74` (`actual=126`, `pred=74.08`, error `-51.92`, NASA `53.26`), and Engine `89` (`actual=136`, `pred=92.57`, error `-43.43`, NASA `27.24`).

---

## 5. Automated Inference & Demonstration Health Categories

`src/predict.py` validates `.txt` (26-column C-MAPSS) or `.csv` inputs without requiring RUL labels, enforces complete histories starting at `cycle = 1` with contiguous cycles, loads **only** trusted local `.joblib` pipelines from `models/`, and emits CSV/JSON outputs with illustrative thresholds:
- **Critical:** `predicted_rul <= 30` (`19` official test engines)
- **Watch:** `30 < predicted_rul <= 60` (`16` official test engines)
- **Healthy:** `predicted_rul > 60` (`65` official test engines)

These categories are demonstration-only thresholds, not certified health states, calibrated probabilities, or maintenance approvals. Measured batch runtime on `13,096` rows (`100` test engines): `1.4825s` CLI (`1.178s–1.191s` core evaluation).

---

## 6. Limitations & Future Improvements

1. **Single Condition & Fault Mode:** `FD001` covers sea-level operation and HPC degradation only; multi-regime assets (`FD002`, `FD004`, or industrial diesel engines) require operating-regime clustering/normalization.
2. **Point Estimates Only:** No prediction intervals or conformal uncertainty bounds are emitted yet.
3. **Future Enhancements (Phase 5+):** Interactive Streamlit monitoring dashboard (`app/streamlit_app.py`), `README.md` portfolio polish, asymmetric loss / post-prediction calibration experiments (in CV, never tuned on test), and optional MATLAB analytical diagnostics if a MATLAB runtime is available.
