# EngineSense — Technical Interview Guide (22 Project-Specific Q&A)

### 1. What is Remaining Useful Life (RUL), and how is it formulated here?
RUL is the number of remaining operating cycles before an engine reaches its failure criterion (`RUL = max_cycle - current_cycle` on run-to-failure trajectories). In EngineSense, RUL is framed as a **causal point-in-time regression problem** at each observed operating cycle using only current and past sensor measurements.

### 2. Why is NASA C-MAPSS FD001 relevant to industrial analytics roles, and what is its main limitation?
FD001 captures multivariate noisy sensor drift, varying initial wear, and exponential degradation common to rotating machinery. Its limitation is that it simulates **one sea-level operating condition and one fault mode (HPC degradation)**—not multi-regime industrial diesel or emission-reduction equipment.

### 3. Why did you split by `engine_id` instead of random row-level train/test splitting?
Adjacent cycles of the same engine (`cycle 100` and `cycle 101`) are strongly autocorrelated. Random row splitting places neighboring snapshots of the same engine in both training and validation, inflating validation metrics through trajectory memorization. `GroupShuffleSplit` and `GroupKFold` keep every engine completely intact in one fold.

### 4. How did you prevent look-ahead data leakage in time-series feature engineering?
`src/features.py` sorts each engine ascending by `cycle`, groups strictly by `engine_id`, and uses only **trailing windows** (`rolling(..., center=False)`), **positive lags** (`shift(1)`, `shift(5)`), causal diffs, and a causal trailing OLS slope (`window=10`). Cycle-1 lags clamp to the engine's own cycle-1 reading rather than using backward fill (`bfill`).

### 5. How do your automated tests prove causality?
`tests/test_features_and_preprocessing.py::test_strict_causality_future_perturbation_and_truncation` and `tests/test_dashboard.py::test_sensor_history_extraction_and_historical_replay_causality` overwrite sensor readings strictly after cycle `t` (`s11_Ps30 = 99999.0`) and assert with `pd.testing.assert_frame_equal` that all features and replayed predictions at cycles `<= t` remain bit-for-bit identical.

### 6. Why did you fit constant-sensor selection and `SimpleImputer` inside each `GroupKFold` fold?
Fitting selectors or scalers across the full 80-engine dataset leaks validation-fold variance and summary statistics into training. Putting `TrainFittedSensorSelector` and `SimpleImputer` inside `CausalPreprocessingPipeline` ensures every CV fold fits only on its `64` training engines.

### 7. Why didn't you drop sensors like `s8_Nf` (`std ≈ 0.071`) that have a tiny coefficient of variation?
`s8_Nf` (`~2388 rpm`) and `s13_NRf` have large baseline offsets, making relative variance (`CV ≈ 3e-5`) appear tiny, yet both correlate strongly (`r ≈ -0.56`) with remaining cycles. We filtered strictly zero-variance channels (`nunique == 1`) and tested near-constant discrete `s6_P15` (`nunique=2`) via Experiment C CV ablation.

### 8. Why did piecewise capping at 125 cycles improve performance even when evaluated against uncapped `RUL_raw`?
Early in an engine's life, sensors sit on a flat healthy baseline with random manufacturing variation. Capping training targets at `125` (`min(RUL_raw, 125)`) stops the model from fitting noise across `RUL 130–360`, cutting 5-fold CV OOF MAE from `25.46` to `20.34` for HistGB and `31.36` to `21.33` for Ridge against raw `RUL_raw` endpoints.

### 9. What trade-off does the 125-cycle training cap introduce?
On the official test set, engines with `actual_rul > 100` (`n=33`) are underestimated by `-9.93` cycles on average because predictions cannot exceed the `~125` cap ceiling (e.g., Engine 45 and Engine 74). Meanwhile, accuracy near failure (`0–30` cycles, `n=25`) is much sharper at `6.493` MAE.

### 10. Why did `current_sensors` (`16` features) slightly beat `full_causal` (`181` features) under uncapped `RUL_raw`, yet lose once `RUL_capped=125` was applied?
Under uncapped `RUL_raw`, `181` noisy rolling/lag features allowed trees to overfit early-cycle baseline fluctuations where true RUL varied widely (`128–362`). Once `RUL_capped=125` removed that early healthy-region target noise, the smoothed rolling means and slopes in the `181`-feature set captured active degradation much more accurately (`20.344` vs `25.460` CV MAE).

### 11. Why choose `HistGradientBoostingRegressor` over deep learning (LSTM/Transformer)?
With `20,631` tabular time-series rows and `181` engineered historical features, `HistGradientBoostingRegressor` trains in `~6 seconds` on CPU (`100` engines), handles unscaled features natively, avoids hyperparameter fragility on small (`100`-engine) fleets, and achieved `12.543` MAE (`0.829` $R^2$) on `FD001`.

### 12. What is the difference between MAE, RMSE, and $R^2$ in RUL regression?
- **MAE (`12.543` cyc):** Average absolute cycle error; directly interpretable in maintenance planning units.
- **RMSE (`17.172` cyc):** Penalizes large outlier errors quadratically (`RMSE > MAE` reveals tail outliers).
- **$R^2$ (`0.829`):** Proportion of target variance explained by predictions—not "classification accuracy."

### 13. Why can $R^2$ turn negative on fixed lifecycle slices (e.g., 90% lifecycle) even when MAE is small (`6.99` cyc)?
At a narrow fixed lifecycle fraction (`90%`), all 20 engines have similarly small remaining lives, so total target variance $\text{Var}(y)$ is tiny. Because $R^2 = 1 - \text{SSE}/\text{SST}$, small absolute errors can still exceed $\text{SST}$, making MAE and RMSE more informative there.

### 14. Explain the NASA PHM08 asymmetric scoring function and why late predictions are penalized harder.
For signed error $d = \hat{y} - y$: if $d < 0$ (early), penalty is $e^{-d/13} - 1$; if $d \ge 0$ (late), penalty is $e^{d/10} - 1$. Dividing by `10` instead of `13` makes positive (late) errors grow faster exponentially because predicting failure *too late* risks unplanned breakdown, whereas predicting *early* schedules maintenance conservatively.

### 15. How did you handle numerical overflow in the NASA PHM score?
`src/metrics.py` uses `np.expm1` for numerical precision near `0` and clips exponents at `700.0` (well within `float64` max `exp(709.78)`) while recording `nasa_overflow_clipped` (`0` across all EngineSense evaluations), avoiding silent distortion for realistic errors.

### 16. Why evaluate one endpoint per validation/test engine instead of averaging across all rows?
Row-level scoring over-weights longer-lived engines (more rows) and mixes easy early cycles with critical late cycles. In real fleet deployment and in `test_FD001.txt`, each engine is scored once at its **latest observed operating cycle**.

### 17. Why was the official test set kept completely untouched until Phase 4?
Using `test_FD001.txt` or `RUL_FD001.txt` to tune caps (`125`), drop `s6_P15`, or select hyperparameters causes test-set leakage and invalidates generalization claims. Selection was frozen after Phase 3 CV (`20.344` MAE) and Phase 4 executed a single refit + evaluation (`12.543` MAE).

### 18. How does `src/predict.py` protect against bad data and unsafe deserialization?
It validates exact `26`-column schema, numeric/finite values, positive integer IDs, zero duplicates, contiguous cycles starting at `1`, and **absence of target columns**; it also restricts `.joblib` loading strictly to `models/` (`load_trusted_model`) and rejects user-uploaded binary model files.

### 19. Why does `src/predict.py` require complete engine history starting at `cycle = 1`?
Causal rolling statistics (`w=20`) and initial-value lag clamping (`causal_initial_clamp`) anchor early cycles to the engine's `cycle = 1` baseline. Accepting partial mid-life snippets without `cycle = 1` would silently shift rolling baselines and degrade predictions.

### 20. How does Streamlit caching work in `app/streamlit_app.py` without leaking user uploads?
`@st.cache_resource` caches the read-only `final_model.joblib` once per server process, and `@st.cache_data` caches immutable report CSVs/JSONs. User-uploaded files in `Batch Prediction` are parsed in temporary directories, never decorated with `@st.cache_*`, and stored only in per-session `st.session_state`.

### 21. Why did you keep `models/selected_model.joblib` separate from `models/final_model.joblib`?
`selected_model.joblib` is the `80`-engine development model preserved as an audit checkpoint for Phase 3 CV/holdout metrics, while `final_model.joblib` is the `100`-engine refit used for official test evaluation and production-style batch inference.

### 22. How would you extend EngineSense for multi-condition industrial equipment (like `FD002`/`FD004` or diesel engines)?
Cluster or regress operating-regime variables (`op_setting_1..3` / load/ambient temperature) strictly on training data to apply regime-specific sensor normalization (residuals from healthy baseline), incorporate multi-fault diagnostics, and add conformal prediction intervals for calibrated maintenance decision support.
