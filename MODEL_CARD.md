# Model Card — EngineSense RUL Predictor (`hgb_lr008_it150_l15_reg10__capped125`)

## 1. Model Details
- **Model Name:** `hgb_lr008_it150_l15_reg10__capped125`
- **Architecture:** Scikit-learn `Pipeline` combining `CausalPreprocessingPipeline` (`TrainFittedSensorSelector` + causal time-series feature builder + median `SimpleImputer`) and `HistGradientBoostingRegressor`.
- **Hyperparameters:** `learning_rate=0.08`, `max_iter=150`, `max_leaf_nodes=15`, `min_samples_leaf=30`, `l2_regularization=10.0`, `random_state=42`.
- **Artifact Format:** `.joblib` (`artifact_format_version: 1.0.0`) paired with JSON metadata (`models/final_model_metadata.json`).
- **Developer / Context:** Academic portfolio prototype for predictive maintenance analytics. **Not affiliated with NASA or Rolls-Royce.**

## 2. Intended Purpose & Out-of-Scope Applications
- **Intended Purpose:** Educational and portfolio demonstration of Remaining Useful Life (RUL) regression on historical or simulated turbofan run-to-failure sensor streams matching the NASA C-MAPSS `FD001` schema.
- **Out-of-Scope / Prohibited Uses:**
  - Real-world aircraft engine maintenance, flight dispatch, or safety-critical asset decisions.
  - Proprietary diesel, marine, or emission-reduction equipment telemetry without domain retraining and validation.
  - Multi-operating-regime or multi-fault-mode prediction without regime normalization.

## 3. Training Data & Feature Requirements
- **Training Dataset:** Official NASA C-MAPSS `train_FD001.txt` (`100` simulated engines, `20,631` cycle records, sea-level operating condition, single High-Pressure Compressor fault mode).
- **Target Definition & Cap:** Trained on `RUL_capped = min(max_cycle - cycle, 125)` to suppress healthy early-life baseline variance; evaluated against **uncapped** official `RUL_FD001.txt`.
- **Input Schema & Feature Count (`181` predictors):**
  - Requires all `26` documented C-MAPSS columns (`engine_id`, `cycle`, `op_setting_1..3`, `s1_T2..s21_W32`) with complete history starting at `cycle = 1` and contiguous integer cycles per engine.
  - Drops `6` strictly constant sensors (`s1_T2`, `s5_P2`, `s10_epr`, `s16_farB`, `s18_Nf_dmd`, `s19_PCNfR_dmd`), retains `15` sensors (`s2_T24..s21_W32` including `s6_P15`) × `12` causal features (`current`, trailing rolling `mean` & `std` for windows `5, 10, 20`, causal `lag_1`, `lag_5`, `diff_1`, `diff_5`, `10`-cycle rolling OLS `slope`) + `cycle`.
  - Excludes `engine_id`, `op_setting_1..3`, and all `RUL_*` target columns.
- **Postprocessing:** Predictions clipped at `>= 0.0` operating cycles.

## 4. Quantitative Evaluation Summary

| Evaluation Split | Scope | MAE | RMSE | $R^2$ | Mean Signed Error | NASA Mean Penalty |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| **5-Fold GroupKFold CV** (`80`-engine dev) | 80 OOF endpoints | 20.344 | 26.640 | 0.449 | +2.050 | 62.457 |
| **Held-Out Validation** (`20`-engine dev) | 20 endpoints | 19.448 | 24.011 | 0.295 | +7.104 | 13.990 |
| **Official Test (`test_FD001.txt`)** (`100`-eng final) | 100 endpoints | **12.543** | **17.172** | **0.829** | **+0.556** | **5.175** |

### Official Test Baseline Comparison (`n = 100`, All Refitted on 100 Training Engines)
- **Dummy Median (`RUL_raw`):** MAE `39.080`, RMSE `49.820`, $R^2$ `-0.437`, NASA Total `166,570.543` (`67.90%` relative MAE reduction by final model).
- **Cycle-Only Linear (`RUL_raw`):** MAE `33.458`, RMSE `39.310`, $R^2$ `0.105`, NASA Total `17,239.683` (`62.51%` relative MAE reduction by final model).

## 5. Error Analysis & Limitations
- **Performance by True Official RUL Range (`n = 100`):**
  - `0–30 cycles` (`n=25`): MAE `6.493`, MedianAE `3.671`, Mean Signed Error `+3.874`
  - `31–60 cycles` (`n=14`): MAE `10.854`, Mean Signed Error `+7.943`
  - `61–100 cycles` (`n=28`): MAE `13.669`, Mean Signed Error `+6.256`
  - `>100 cycles` (`n=33`): MAE `16.889`, Mean Signed Error `-9.927`
- **Capped-Target Ceiling:** Because training labels were capped at `125` cycles, the model cannot predict above `~125`, causing systematic underestimation (`-9.927` mean signed error) when true remaining life exceeds `100` cycles.
- **Overestimation Rate:** `59.0%` of official test predictions are positive (`predicted > actual`), carrying higher asymmetric NASA PHM penalty than early warnings.
- **Point Estimates Only:** No calibrated prediction intervals or failure probabilities are emitted.

## 6. Security, Trusted Loading & Reproduction
- **Trusted Loading Requirement:** `.joblib` files use Python `pickle` serialization under the hood and **must only be loaded from trusted local sources**. `src/predict.py` (`load_trusted_model`) refuses to deserialize artifacts outside `models/` and never accepts user-uploaded model binaries.
- **Recreation Commands:**
  ```bash
  python scripts/download_dataset.py
  python -m src.final_train
  python -m src.final_evaluate
  ```
