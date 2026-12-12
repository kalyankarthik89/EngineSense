# EngineSense — 90-Second Recruiter & Portfolio Demo Script

**Goal:** Deliver a crisp, technical, and honest 90-second walkthrough covering business value, zero-leakage ML engineering, measured results, and live interactive software.

---

### 0:00 – 0:15 | Problem & Dataset Context
> *"Hi, I built **EngineSense**, an end-to-end predictive maintenance and Remaining Useful Life prediction system using NASA's C-MAPSS FD001 turbofan simulation dataset — 20,631 training cycles across 100 run-to-failure engines and 13,096 test cycles across 100 separate engines with 21 sensor channels. While this is simulated aerospace data rather than proprietary diesel telemetry, the time-series pipeline is designed around real industrial asset monitoring."*

### 0:15 – 0:35 | Leakage-Safe Engineering & Model Selection
> *"A common mistake in equipment prognostics is random row-level splitting or centered rolling windows, which leak future sensor wear into earlier cycles. In EngineSense, I enforced strict engine-level `GroupShuffleSplit` and 5-fold `GroupKFold`, built 181 strictly trailing causal rolling, lag, difference, and OLS-slope features fitted inside each fold, and ran 27 cross-validation experiments. Capping early healthy RUL at 125 cycles with a HistGradientBoostingRegressor cut 5-fold CV MAE to 20.34 cycles."*

### 0:35 – 0:50 | Official Test Benchmark
> *"After freezing the configuration and refitting on all 100 training engines, a single one-shot evaluation on the untouched official test set achieved **12.543 cycles MAE**, **17.172 RMSE**, and **0.829 R²** — a **67.90% MAE reduction** over a median baseline and **62.51%** over a cycle-only linear baseline, with **6.493 cycles MAE** within 30 cycles of failure."*

### 0:50 – 1:20 | Live Streamlit Dashboard Walkthrough
1. **Fleet Overview (`fleet-overview.png`):** Show `100` simulated engines (`65 Healthy`, `16 Watch`, `19 Critical` demonstration tiers), watchlist, and what-if threshold controls.
2. **Individual Engine Analysis (`engine-analysis.png`):** Select Engine `3`, drag the historical replay slider to cycle `85`, and show how predictions (`114.5 cyc`) update causally using only cycles `1–85`.
3. **Batch Prediction (`batch-prediction.png`):** Upload a multi-engine CSV, reject malformed/target-leaking files cleanly, run inference (`<0.1s` for 2 engines, `1.48s` for 100 engines), and export CSV/JSON.

### 1:20 – 1:30 | Testing, CI & Honest Limitations
> *"The project includes 39 automated pytest tests covering causality, validation, and Streamlit AppTest, plus GitHub Actions CI. I also document key limitations: FD001 simulates a single operating regime and fault mode, the 125-cycle cap underestimates engines with >100 cycles remaining, and outputs are deterministic point estimates not certified for real maintenance."*
