# EngineSense — Dataset Report (`NASA C-MAPSS FD001`)

> **Domain Disclaimer:** The NASA C-MAPSS `FD001` dataset represents **simulated commercial turbofan engine degradation** generated using the MATLAB/Simulink C-MAPSS thermodynamic simulator under sea-level operating conditions and a single fault mode (High-Pressure Compressor degradation). It is **not** actual Rolls-Royce diesel engine or emission-reduction equipment telemetry.

---

## 1. Source & Provenance

- **Dataset:** NASA C-MAPSS Jet Engine Simulated Data (`FD001` subset)
- **Official Source Page:** https://data.nasa.gov/dataset/cmapss-jet-engine-simulated-data
- **Download Archive URL:** `https://data.nasa.gov/docs/legacy/CMAPSSData.zip` (HTTP 302 redirect to `https://data-nasa-bucket-production.s3.us-east-1.amazonaws.com/legacy/CMAPSSData.zip`)
- **Retrieval Date (UTC):** `2026-12-12T04:46:08Z`
- **Reference Paper:** A. Saxena, K. Goebel, D. Simon, and N. Eklund, *"Damage Propagation Modeling for Aircraft Engine Run-to-Failure Simulation"*, PHM08, Denver, CO, Oct 2008.
- **Verified SHA-256 Checksums:**
  - `CMAPSSData.zip`: `74bef434a34db25c7bf72e668ea4cd52afe5f2cf8e44367c55a82bfd91a5a34f`
  - `train_FD001.txt`: `963b5e22825b34d8b21c69e1aeb4af3e647050eb672ee8834ba4b5d91d2de0f8`
  - `test_FD001.txt`: `3cda7109ce17bafb5443f2ac926cfcf88154b941b8c4cf95eb55d1ddd6f52851`
  - `RUL_FD001.txt`: `a19c8ec94931949d0485bdc35118206e9c81c4547b422efb9cf86f4ceddbceca`

---

## 2. Dataset Dimensions & Schema

Each `.txt` trajectory file is whitespace-delimited with 26 numeric columns (2 `int64` index columns, 3 `float64` operational settings, and 21 `float64` sensor channels). Trailing whitespace at line endings is handled cleanly via `sep=r"\s+"`.

| File | Rows | Columns | Unique Engines | Missing Values | Exact Duplicates | `(engine_id, cycle)` Duplicates |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `train_FD001.txt` | 20,631 | 26 | 100 (IDs `1..100`) | 0 | 0 | 0 |
| `test_FD001.txt` | 13,096 | 26 | 100 (IDs `1..100`) | 0 | 0 | 0 |
| `RUL_FD001.txt` | 100 | 1 | 100 (aligned `1..100`) | 0 | — | — |

Canonical schema definitions are centralized in [src/schema.py](file:///Users/kalyankarthik/Desktop/EngineSense/src/schema.py), mapping columns `1..26` to `engine_id`, `cycle`, `op_setting_1..3`, and `s1_T2..s21_W32` per Table 2 of Saxena et al. (2008).

---

## 3. Cycle Ordering & Engine Lifetime Analysis

- **Cycle Continuity & Monotonicity:** Every engine in both `train_FD001.txt` and `test_FD001.txt` begins at `cycle = 1`, increments strictly monotonically by `+1` per row, and has zero missing intermediate cycles (`min == 1`, `max == count`).
- **Training Run-to-Failure Lifetimes (`train_FD001.txt`):**
  - Min: `128` cycles | 25th percentile: `177.0` | Median: `199.0` | Mean: `206.31` | 75th percentile: `229.2` | Max: `362` | Std: `46.34`.
- **Test Truncated Trajectories (`test_FD001.txt`):**
  - Observed length — Min: `31` cycles | 25th percentile: `88.8` | Median: `133.5` | Mean: `130.96` | 75th percentile: `164.2` | Max: `303` | Std: `53.59`.
- **Test True RUL Alignment (`RUL_FD001.txt`):**
  - Verified 1-to-1 positional match with sorted test engine IDs `1..100`, all non-negative integers.
  - True RUL — Min: `7` cycles | 25th percentile: `32.75` | Median: `86.0` | Mean: `75.52` | 75th percentile: `112.25` | Max: `145` | Std: `41.76`.
  - Implied total test engine life (`last_observed_cycle + true_rul`): Min `141`, Median `199.0`, Mean `206.48`, Max `341` — closely matching the training fleet lifetime distribution.

---

## 4. Operational Settings & Sensor Characteristics (Train Only)

Per strict leakage-prevention rules, all channel statistics and constant/near-constant classifications below were computed **exclusively on `train_FD001.txt`**:

### Operational Settings
- `op_setting_1`: range `[-0.0087, 0.0087]`, mean `-0.000009`, std `0.002187` (158 unique values; minor sea-level jitter).
- `op_setting_2`: range `[-0.0006, 0.0006]`, mean `0.000002`, std `0.000293` (13 unique values; minor sea-level jitter).
- `op_setting_3`: constant `100.0` (`nunique = 1`, `std = 0.0`) — represents fixed sea-level Throttle Resolver Angle (TRA = 100) across all `FD001` cycles.

### Sensor Classification (`train_FD001.txt` Only)

1. **Strictly Constant Sensors (6 channels — candidates for deterministic removal fit on train fold):**
   - `s1_T2` (`518.67 °R`, `nunique=1`)
   - `s5_P2` (`14.62 psia`, `nunique=1`, float representation noise `std=5.33e-15`)
   - `s10_epr` (`1.30`, `nunique=1`)
   - `s16_farB` (`0.03`, `nunique=1`, float representation noise `std=3.47e-18`)
   - `s18_Nf_dmd` (`2388.0 rpm`, `nunique=1`)
   - `s19_PCNfR_dmd` (`100.0 rpm`, `nunique=1`)

2. **Near-Constant Discrete Sensor (1 channel — evaluate in Phase 2/3 via CV):**
   - `s6_P15` (`min=21.60`, `max=21.61 psia`, `nunique=2`): takes `21.61` in `20,225` rows (`98.03%`) and `21.60` in `406` rows (`1.97%`), with weak correlation (`r = -0.1283`) to training remaining cycles.

3. **Informative Degrading Sensors (14 channels):**
   - **Rising as engine degrades (negative correlation with training remaining cycles):**
     `s11_Ps30` (`-0.6962`), `s4_T50` (`-0.6789`), `s15_BPR` (`-0.6427`), `s2_T24` (`-0.6065`), `s17_htBleed` (`-0.6062`), `s3_T30` (`-0.5845`), `s8_Nf` (`-0.5640`), `s13_NRf` (`-0.5626`), `s9_Nc` (`-0.3901`), `s14_NRc` (`-0.3068`).
   - **Falling as engine degrades (positive correlation with training remaining cycles):**
     `s12_phi` (`+0.6720`), `s7_P30` (`+0.6572`), `s21_W32` (`+0.6357`), `s20_W31` (`+0.6294`).

### Critical Feature Engineering Observation
- Notice that `s8_Nf` and `s13_NRf` have small relative variance (`std ≈ 0.071 rpm` around `2388.1 rpm`), so naive relative-variance / CV thresholds would mistakenly discard them—yet they correlate strongly (`r ≈ -0.56`) with remaining cycles!
- Notice also that `s9_Nc` and `s14_NRc` are strongly collinear (`r = 0.96`), and individual trajectories show substantial cycle-to-cycle measurement noise, motivating causal rolling mean/std and lag-delta features in Phases 2–3.
- Early cycles of each engine display a nearly flat healthy baseline before exponential fault propagation accelerates, motivating evaluation of piecewise-linear RUL capping in Phase 2+.

---

## 5. Generated Exploratory Artifacts

- Notebook: [notebooks/01_dataset_exploration.ipynb](file:///Users/kalyankarthik/Desktop/EngineSense/notebooks/01_dataset_exploration.ipynb) (18 cells, 9 code cells executed sequentially with 0 errors)
- Figures:
  - [01_engine_lifetimes_and_test_truncation.png](file:///Users/kalyankarthik/Desktop/EngineSense/reports/figures/01_engine_lifetimes_and_test_truncation.png)
  - [02_train_sensor_distributions.png](file:///Users/kalyankarthik/Desktop/EngineSense/reports/figures/02_train_sensor_distributions.png)
  - [03_train_sensor_correlation_heatmap.png](file:///Users/kalyankarthik/Desktop/EngineSense/reports/figures/03_train_sensor_correlation_heatmap.png)
  - [04_representative_sensor_trends.png](file:///Users/kalyankarthik/Desktop/EngineSense/reports/figures/04_representative_sensor_trends.png)
  - [05_constant_and_near_constant_sensors.png](file:///Users/kalyankarthik/Desktop/EngineSense/reports/figures/05_constant_and_near_constant_sensors.png)
