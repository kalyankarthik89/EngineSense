# EngineSense — Phase 2 Preprocessing & Feature Engineering Report

> **Scope:** Documents the verified, leakage-safe data preparation, RUL target construction, engine-level splitting, causal time-series feature engineering, preprocessing pipeline, and endpoint validation protocol implemented in Phase 2 on **NASA C-MAPSS FD001** (simulated commercial turbofan degradation; no ML models trained in Phase 2).

---

## 1. Configuration & Reproducibility

All pipeline parameters are centralized in [config/pipeline_config.yaml](file:///Users/kalyankarthik/Desktop/EngineSense/config/pipeline_config.yaml) and loaded via [src/config.py](file:///Users/kalyankarthik/Desktop/EngineSense/src/config.py):

- **Global / Split / Cutoff Random Seed:** `42`
- **Split Metadata Artifact:** [data/processed/split_metadata.json](file:///Users/kalyankarthik/Desktop/EngineSense/data/processed/split_metadata.json)
- **Canonical Schema:** [src/schema.py](file:///Users/kalyankarthik/Desktop/EngineSense/src/schema.py) (`26` columns: `engine_id`, `cycle`, `op_setting_1..3`, `s1_T2..s21_W32`)

---

## 2. Dataset Splits & Group Cross-Validation

Using `GroupShuffleSplit` on `engine_id` (`val_size = 0.20`, `random_seed = 42`) applied **exclusively to `train_FD001.txt`** via [src/splitting.py](file:///Users/kalyankarthik/Desktop/EngineSense/src/splitting.py):

| Partition | Engines | Rows | Mean Cycles / Engine | `RUL_raw` Range (Mean) | `RUL_capped` Range (Mean) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **Training Split** | 80 | 16,561 | 207.01 | `0..361` (`108.38`) | `0..125` (`86.96`) |
| **Held-Out Validation Split** | 20 | 4,070 | 203.50 | `0..268` (`105.49`) | `0..125` (`—`) |
| **Official Test Set (Isolated)** | 100 | 13,096 | 130.96 (observed) | `7..145` (`75.52`, at endpoint) | — |

- **Zero Engine Overlap:** Verified `set(train_engines) ∩ set(val_engines) = ∅`.
- **5-Fold `GroupKFold` on Training Split:** Each fold fits on `64` engines and validates on `16` disjoint engines with zero group overlap across all 5 folds.
- **Test Isolation:** `test_FD001.txt` and `RUL_FD001.txt` are never merged with training records and never referenced when choosing caps, sensors, scalers, or validation cutoffs.

---

## 3. RUL Target Engineering

Implemented in [src/targets.py](file:///Users/kalyankarthik/Desktop/EngineSense/src/targets.py):

- **Raw RUL (`RUL_raw`):**
  $$\text{RUL}_{\text{raw}}(e, t) = \max_{t' \in \text{cycles}(e)} t' - t$$
- **Piecewise-Capped RUL (`RUL_capped`):**
  $$\text{RUL}_{\text{capped}}(e, t) = \min\big(\text{RUL}_{\text{raw}}(e, t),\; 125\big)$$

Both targets are retained side-by-side (`RUL_raw` and `RUL_capped`) so Phase 4 cross-validation can empirically compare raw vs. piecewise-capped targets without prematurely assuming superiority.

---

## 4. Train-Fitted Sensor Selection Rules

Implemented via `TrainFittedSensorSelector` in [src/preprocessing.py](file:///Users/kalyankarthik/Desktop/EngineSense/src/preprocessing.py), fitted **strictly on the 80 training engines** (and designed to be re-fitted independently inside each `GroupKFold` training fold):

- **Excluded Strictly Constant Sensors (`6` channels, `nunique = 1` or `std <= 1e-12` on train):**
  - `s1_T2` (`std = 0.000e+00`)
  - `s5_P2` (`std = 5.329e-15`)
  - `s10_epr` (`std = 2.221e-16`)
  - `s16_farB` (`std = 1.041e-17`)
  - `s18_Nf_dmd` (`std = 0.000e+00`)
  - `s19_PCNfR_dmd` (`std = 0.000e+00`)
- **Excluded Non-Sensor Metadata / Constant Operating Settings:**
  - `engine_id` (grouping identifier only — never used as a model predictor).
  - `op_setting_1`, `op_setting_2`, `op_setting_3` excluded in `FD001` single sea-level condition config (`include_op_settings: false`).
- **Retained Predictors (`15` sensors + `cycle`):**
  - `cycle` (retained for predictive evaluation and future comparison against a cycle-only baseline).
  - `14` continuous informative sensors: `s2_T24`, `s3_T30`, `s4_T50`, `s7_P30`, `s8_Nf`, `s9_Nc`, `s11_Ps30`, `s12_phi`, `s13_NRf`, `s14_NRc`, `s15_BPR`, `s17_htBleed`, `s20_W31`, `s21_W32` (including `s8_Nf` and `s13_NRf` despite small raw variance, since they carry strong degradation correlation).
  - `1` near-constant discrete sensor retained by default (`s6_P15`, `nunique=2`), with configurable ablation toggle `near_constant_nunique_tol: 2` to compare 15 vs. 14 sensors in validation.

---

## 5. Causal Time-Series Feature Engineering & Missing-Value Handling

Implemented in [src/features.py](file:///Users/kalyankarthik/Desktop/EngineSense/src/features.py). Every operation sorts rows by `["engine_id", "cycle"]` and groups strictly by `engine_id` before transforming:

### Engineered Features per Selected Sensor (`12` features / sensor)
1. **Current value (1):** $x_t$
2. **Causal trailing rolling mean (3, windows $w \in \{5, 10, 20\}$):**
   $$\mu_{t, w} = \frac{1}{|W_{t,w}|}\sum_{\tau=\max(1, t-w+1)}^{t} x_\tau$$
3. **Causal trailing rolling sample std (3, windows $w \in \{5, 10, 20\}$):**
   $$\sigma_{t, w} = \sqrt{\frac{1}{|W_{t,w}| - 1}\sum_{\tau=\max(1, t-w+1)}^{t} (x_\tau - \mu_{t,w})^2} \quad (\text{set to } 0.0 \text{ at } t=1)$$
4. **Causal lag features (2, $k \in \{1, 5\}$):**
   $$\text{lag}_{t, k} = x_{\max(1,\; t - k)}$$
5. **Causal change / difference features (2, $k \in \{1, 5\}$):**
   $$\text{diff}_{t, k} = x_t - x_{\max(1,\; t - k)}$$
6. **Causal rolling OLS slope (1, window $w = 10$):**
   $$\text{slope}_{t, 10} = \frac{\sum_{j=0}^{m-1} (j - \bar{j})(x_{t-m+1+j} - \bar{x})}{\sum_{j=0}^{m-1} (j - \bar{j})^2}, \quad m = \min(t, 10) \quad (\text{set to } 0.0 \text{ at } t=1)$$

### Feature Count & Early-Cycle Strategy
- **Exact Engineered Feature Count:**
  - With `15` selected sensors + `cycle`: $15 \times 12 + 1 = \mathbf{181}$ **features**.
  - Ablation with `14` sensors (`s6_P15` excluded) + `cycle`: $14 \times 12 + 1 = \mathbf{169}$ **features**.
- **Early-Cycle Handling (`causal_initial_clamp`):** Lags at $t \le k$ clamp to the engine's own `cycle = 1` reading ($x_1$); cycle-1 rolling std and slope are set to `0.0`. Zero backward-filling from future observations occurs, resulting in `0` missing values after feature generation. A train-fitted median `SimpleImputer` remains in the pipeline as an inference safety net.

---

## 6. Preprocessing Pipeline & Leakage Prevention

`CausalPreprocessingPipeline` ([src/preprocessing.py](file:///Users/kalyankarthik/Desktop/EngineSense/src/preprocessing.py)) encapsulates:
1. Explicit stripping of any target columns (`RUL`, `RUL_raw`, `RUL_capped`, `true_rul`).
2. `TrainFittedSensorSelector` fitted exclusively on the fitting partition.
3. Causal feature generation via `build_causal_features` with deterministic column ordering (`feature_names_out_`).
4. Train-fitted `SimpleImputer(strategy="median")`.
5. Configurable train-fitted `StandardScaler` (`scale_features=True` for linear/regularized baselines; `scale_features=False` for tree ensembles).

---

## 7. Endpoint Validation Cutoff Methodology

Implemented in [src/validation_protocol.py](file:///Users/kalyankarthik/Desktop/EngineSense/src/validation_protocol.py):

- **Primary Endpoint Protocol (20 endpoints, 1 per held-out validation engine):**
  - Samples one deterministic cutoff cycle per validation engine (`seed = 42`, fraction $\in [0.35, 0.85]$, constrained to `cutoff >= 25` and `remaining >= 5`) without inspecting `test_FD001.txt` or `RUL_FD001.txt`.
  - Truncates each validation engine strictly at `cycle <= cutoff_cycle` before computing features (`2,622` truncated history rows $\rightarrow$ `20` endpoint feature rows of shape `(20, 181)`).
  - Observed primary cutoff cycles: min `63`, median `141.0`, mean `131.1`, max `208`.
  - Reference `RUL_raw`: min `27`, median `67.0`, mean `72.4`, max `148` (`RUL_capped`: max `125`, mean `71.25`).
- **Secondary Multi-Cutoff Schedule (`80` checkpoints):** Fixed lifecycle fractions `[0.25, 0.50, 0.75, 0.90]` across the `20` validation engines for stage-wise error analysis in Phase 4.
- **Row-Level vs. Endpoint-Level Evaluation:** Row-level evaluation scores every cycle (`4,070` rows), which over-weights longer-lived engines and mixes early healthy cycles with late failure cycles. Endpoint-level evaluation scores one prediction at the final observed cycle per engine—matching real deployment and official `FD001` test scoring.

---

## 8. Verification Summary

- **Automated Test Suite (`pytest -v`):** **17 passed, 0 failed** across [tests/test_data_and_targets.py](file:///Users/kalyankarthik/Desktop/EngineSense/tests/test_data_and_targets.py), [tests/test_splitting_and_protocol.py](file:///Users/kalyankarthik/Desktop/EngineSense/tests/test_splitting_and_protocol.py), and [tests/test_features_and_preprocessing.py](file:///Users/kalyankarthik/Desktop/EngineSense/tests/test_features_and_preprocessing.py) (including explicit future-perturbation causality tests).
- **Preparation Script (`python -m src.prepare_data`):** Executed cleanly with exact feature dimensions `(16561, 181)` train / `(4070, 181)` full val / `(20, 181)` validation endpoints.
- **Notebook 02 ([notebooks/02_preprocessing_and_feature_engineering.ipynb](file:///Users/kalyankarthik/Desktop/EngineSense/notebooks/02_preprocessing_and_feature_engineering.ipynb)):** All `10` code cells (`17` total cells) executed sequentially with `0` errors.
- **Generated Visualizations:**
  - [06_rul_raw_vs_capped_and_splits.png](file:///Users/kalyankarthik/Desktop/EngineSense/reports/figures/06_rul_raw_vs_capped_and_splits.png)
  - [07_causal_rolling_and_slope_features.png](file:///Users/kalyankarthik/Desktop/EngineSense/reports/figures/07_causal_rolling_and_slope_features.png)
  - [08_validation_cutoff_protocol.png](file:///Users/kalyankarthik/Desktop/EngineSense/reports/figures/08_validation_cutoff_protocol.png)
