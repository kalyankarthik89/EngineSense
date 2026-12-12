# EngineSense — Phase 3 Model Training, Validation & Selection Report

> **Domain Disclaimer:** EngineSense is developed on the **NASA C-MAPSS FD001** dataset, which represents **simulated commercial turbofan engine degradation** under sea-level operating conditions and a single fault mode (High-Pressure Compressor degradation). It does **not** contain proprietary Rolls-Royce diesel engine or emission-reduction equipment telemetry.

---

## 1. Reproducible Training Pipeline & CLI

- **CLI Command:** `python -m src.train`
- **Configurations:** [config/pipeline_config.yaml](file:///Users/kalyankarthik/Desktop/EngineSense/config/pipeline_config.yaml), [config/model_config.yaml](file:///Users/kalyankarthik/Desktop/EngineSense/config/model_config.yaml)
- **Total End-to-End Runtime (27 CV Experiments + Refit + Held-Out Eval + 10 Figures):** `426.51s` on Apple Silicon MacBook Air (`arm64`)
- **Strict Test Isolation:** Official `test_FD001.txt` and `RUL_FD001.txt` were never loaded or accessed during Phase 3 (`official_test_used: false` in [models/model_metadata.json](file:///Users/kalyankarthik/Desktop/EngineSense/models/model_metadata.json)).

---

## 2. Cross-Validation Protocol & Evaluation Formulas

All candidate models and ablations were evaluated exclusively within the `80`-engine fitting partition using the `5` disjoint `GroupKFold` folds saved in [data/processed/split_metadata.json](file:///Users/kalyankarthik/Desktop/EngineSense/data/processed/split_metadata.json) (`64` fitting engines vs. `16` fold-validation engines per fold). Inside every fold:
1. `TrainFittedSensorSelector`, `SimpleImputer`, and (when required) `StandardScaler` were fitted **only** on that fold's `64` fitting engines.
2. Each fold-validation engine was truncated at a single deterministic pre-failure cutoff (`seed = 42 + fold_idx`), generating `80` identical out-of-fold endpoints across every experiment.
3. Predictions were post-processed consistently with non-negative clipping ($\widehat{\text{RUL}} = \max(\widehat{\text{RUL}}_{\text{raw\_pred}}, 0)$) and evaluated against `RUL_raw` endpoints.

### Evaluation Metrics
- **Signed Error:** $d = \widehat{\text{RUL}} - \text{RUL}_{\text{actual}}$ (positive = late prediction / overestimation; negative = early prediction / underestimation)
- **MAE:** $\frac{1}{n}\sum |d_i|$ | **RMSE:** $\sqrt{\frac{1}{n}\sum d_i^2}$ | **$R^2$:** coefficient of determination
- **NASA PHM08 Asymmetric Score:**
  $$s(d) = \begin{cases} \exp(-d / 13) - 1, & d < 0 \\ \exp(d / 10) - 1, & d \ge 0 \end{cases}$$
  Positive (late) errors grow faster ($\div 10$) than negative (early) errors ($\div 13$) because late failure warnings carry higher operational risk. Computed safely via `np.expm1` with an upper exponent guard of `700.0` (`nasa_overflow_clipped = 0` across all runs).

---

## 3. Stage 1: Model & Hyperparameter Benchmark (Trained on `RUL_raw`, `181` Features)

| Experiment | Family | Features | OOF MAE | OOF RMSE | OOF $R^2$ | Mean Signed Error | NASA Mean | Fold MAE (Mean ± Std) | CV Train Time (s) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `hgb_lr008_it150_l15_reg10` | `hist_gradient_boosting` | 181 | **25.460** | 31.651 | 0.222 | +8.305 | 116.025 | 25.460 ± 5.026 | 9.181 |
| `hgb_lr005_it250_l15` | `hist_gradient_boosting` | 181 | 25.493 | **31.150** | **0.247** | +8.058 | **73.488** | 25.493 ± 4.121 | 14.644 |
| `rf_d10_n120_leaf10_f033` | `random_forest` | 181 | 25.527 | 31.401 | 0.235 | +10.522 | 76.230 | 25.527 ± 2.988 | 49.831 |
| `rf_d12_n100_f033` | `random_forest` | 181 | 25.690 | 31.656 | 0.222 | +10.088 | 95.095 | 25.690 ± 3.397 | 46.932 |
| `hgb_lr003_it250_l31_reg5` | `hist_gradient_boosting` | 181 | 26.069 | 32.367 | 0.187 | +8.734 | 100.348 | 26.069 ± 4.152 | 30.860 |
| `hgb_lr005_it150_l31` | `hist_gradient_boosting` | 181 | 26.133 | 32.001 | 0.205 | +9.343 | 102.947 | 26.133 ± 3.844 | 18.000 |
| `rf_d12_n120_sqrt` | `random_forest` | 181 | 26.849 | 33.818 | 0.112 | +15.217 | 144.708 | 26.849 ± 3.918 | 13.752 |
| `rf_d10_n100_sqrt` | `random_forest` | 181 | 27.845 | 34.865 | 0.057 | +15.632 | 176.460 | 27.845 ± 4.172 | 9.100 |
| `ridge_alpha_10` | `ridge` | 181 | 31.358 | 36.970 | -0.061 | +20.980 | 82.585 | 31.358 ± 4.936 | 0.078 |
| `ridge_alpha_0.1` | `ridge` | 181 | 31.359 | 37.050 | -0.065 | +20.652 | 84.009 | 31.359 ± 4.976 | 0.065 |
| `ridge_alpha_1` | `ridge` | 181 | 31.363 | 37.039 | -0.065 | +20.703 | 83.790 | 31.363 ± 4.975 | 0.066 |
| `ridge_alpha_100` | `ridge` | 181 | 31.419 | 36.844 | -0.054 | +21.534 | 79.618 | 31.419 ± 4.867 | 0.076 |
| `cycle_only_linear` | `cycle_only` | 1 | 35.602 | 42.963 | -0.433 | +16.815 | 354.433 | 35.602 ± 2.314 | 0.005 |
| `dummy_median` | `dummy` | 181 | 37.162 | 44.242 | -0.519 | +25.862 | 330.071 | 37.162 ± 4.467 | 0.002 |
| `dummy_mean` | `dummy` | 181 | 40.062 | 47.592 | -0.758 | +31.240 | 489.701 | 40.062 ± 4.128 | 0.002 |

---

## 4. Stage 2: Structured Ablation Results

### Experiment A — Feature Engineering (`RUL_raw` Target)
| Family | `cycle_only` (1 feat) | `current_sensors` (16 feats) | `full_causal` (181 feats) | Observation |
| :--- | ---: | ---: | ---: | :--- |
| `ridge` (`alpha=10`) | 35.601 | 32.822 | **31.358** | Causal smoothing & slopes aid linear models (`-1.46` MAE) |
| `random_forest` | 28.540 | **24.308** | 25.527 | On uncapped `RUL_raw`, `181` noisy features slightly overfit early cycles |
| `hist_gradient_boosting` | 28.459 | **24.202** | 25.460 | Same pattern under uncapped `RUL_raw` prior to target capping |

### Experiment B — Raw vs. Piecewise-Capped RUL (`125` Cycles, Evaluated Against Identical `RUL_raw` Endpoints)
| Family | `RUL_raw` OOF MAE (RMSE / $R^2$) | `RUL_capped (125)` OOF MAE (RMSE / $R^2$) | Separate Capped-Ref MAE |
| :--- | :--- | :--- | ---: |
| `ridge_alpha_10` | 31.358 (`36.970` / `-0.061`) | **21.331** (`27.605` / `0.409`) | 19.231 |
| `rf_d10_n120_leaf10_f033` | 25.527 (`31.401` / `0.235`) | **21.683** (`27.998` / `0.392`) | 19.583 |
| `hgb_lr008_it150_l15_reg10` | 25.460 (`31.651` / `0.222`) | **20.344** (`26.640` / `0.449`) | 18.244 |

Piecewise capping at `125` cycles dramatically improved every model family on **raw** `RUL_raw` endpoints (`-5.1` to `-10.0` MAE) because sensors are nearly stationary during early healthy operation.

### Experiment C — Near-Constant Sensor `s6_P15` (`RUL_capped = 125`)
| Family | Retain `s6_P15` (181 feats) MAE / NASA Mean | Drop `s6_P15` (169 feats) MAE / NASA Mean |
| :--- | :--- | :--- |
| `ridge_alpha_10__capped125` | 21.331 / 56.952 | **21.007** / 62.488 |
| `rf_d10_n120_leaf10_f033__capped125` | **21.683** / 69.023 | 21.694 / 66.986 |
| `hgb_lr008_it150_l15_reg10__capped125` | **20.344** / 62.457 | 21.299 / 57.036 |

---

## 5. Selected Model & Held-Out Validation (`20` Engines)

- **Pre-Specified Selection Rule:** Lowest 5-fold OOF endpoint MAE across all CV experiments.
- **Frozen Winner:** `hgb_lr008_it150_l15_reg10__capped125` (`HistGradientBoostingRegressor`, `learning_rate=0.08`, `max_iter=150`, `max_leaf_nodes=15`, `min_samples_leaf=30`, `l2_regularization=10.0`, `random_state=42`, trained on `RUL_capped=125` with `181` causal features).
- **Fold-Level MAE (`5` Folds):** `22.712`, `18.823`, `25.630`, `17.432`, `17.125` (mean `20.344 ± 3.698`; OOF `R² = 0.449`, OOF `NASA_mean = 62.457`).
- **Held-Out Primary Endpoint Validation (`n = 20`, single post-freeze run):**
  - **MAE:** `19.448` cycles | **RMSE:** `24.011` cycles | **$R^2$:** `0.295`
  - **Mean Signed Error:** `+7.104` cycles (`70%` overestimation / late rate, `30%` underestimation / early rate)
  - **NASA Score:** Total `279.796`, Mean `13.990`
- **Secondary Lifecycle Checkpoints (`n = 20` each):**
  - `25%` life: MAE `35.125`, RMSE `44.769`, Mean Signed Error `-31.366`
  - `50%` life: MAE `21.208`, RMSE `25.886`, Mean Signed Error `-2.475`
  - `75%` life: MAE `12.931`, RMSE `16.733`, Mean Signed Error `+9.062`
  - `90%` life: MAE `6.991`, RMSE `8.380`, Mean Signed Error `+5.288`
  *(Errors drop monotonically as fault propagation strengthens near end-of-life; negative single-stage $R^2$ reflects compressed target variance within a fixed lifecycle quantile.)*

---

## 6. Model Interpretation & Remaining Limitations

- **Top Permutation Importance Sources (Descriptive):** `cycle` (`17.08%`), `s4_T50` (`15.28%`), `s11_Ps30` (`11.30%`), `s2_T24` (`10.21%`), and `s15_BPR` (`8.65%`), with `5`- and `10`-cycle rolling means dominating top individual features (`s4_T50_roll_mean_5`, `s11_Ps30_roll_mean_5`, `s2_T24_roll_mean_10`). Feature importance indicates predictive association within the model, not physical causality.
- **Saved Development Artifact:** [models/selected_model.joblib](file:///Users/kalyankarthik/Desktop/EngineSense/models/selected_model.joblib) + [models/model_metadata.json](file:///Users/kalyankarthik/Desktop/EngineSense/models/model_metadata.json) (fitted on `80` engines only; reload-verified to `1e-12` tolerance).
- **Limitations:** Small `20`-engine holdout sample size (single outlier Engine `81` with `RUL_raw=148` clipped by the `125` cap produces `-59.42` error and `95.60` NASA penalty), mild `+7.10`-cycle late-prediction bias on held-out endpoints, and `FD001` single-regime simulation scope.
