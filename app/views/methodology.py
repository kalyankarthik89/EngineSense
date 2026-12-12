"""Methodology & Project Information page."""

from __future__ import annotations

import streamlit as st

from app.components import render_disclaimer_banner, render_page_header


def render() -> None:
    render_page_header(
        "Methodology & Project Information",
        "End-to-end leakage-safe predictive maintenance architecture, modeling workflow, and scope boundaries.",
    )
    render_disclaimer_banner(
        "<strong>Important Disclosures:</strong> EngineSense is an <strong>AI-assisted academic portfolio prototype</strong> "
        "built on the public <strong>NASA C-MAPSS FD001</strong> simulated turbofan degradation dataset. This project is "
        "<strong>not affiliated with Rolls-Royce or NASA</strong>, does <strong>not</strong> use Rolls-Royce proprietary "
        "equipment telemetry, and is <strong>not validated for real-world aircraft maintenance or safety-critical deployment</strong>."
    )

    st.subheader("System Architecture")
    st.code(
        """
[NASA C-MAPSS FD001 Raw Files]
   ├── train_FD001.txt (100 engines, 20,631 rows) -> RUL_raw & RUL_capped(125)
   └── test_FD001.txt  (100 separate engines, 13,096 rows) [isolated until Phase 4]
         │
         ▼
[1. Ingestion & Validation] (src/data_loader.py, src/validation.py)
   - 26 documented columns, finite numerics, contiguous cycles starting at 1
         │
         ▼
[2. Engine-Grouped Splitting & Cutoffs] (src/splitting.py, src/validation_protocol.py)
   - 80/20 GroupShuffleSplit + 5-fold GroupKFold (zero engine overlap)
   - Deterministic pre-failure endpoint cutoffs
         │
         ▼
[3. Causal Features & Preprocessing] (src/features.py, src/preprocessing.py)
   - Train-fitted constant-sensor removal (drops 6 constant channels -> 15 sensors)
   - Trailing rolling mean & std (5, 10, 20), lags (1, 5), diffs (1, 5), slope (10) -> 181 features
         │
         ▼
[4. Grouped CV Selection & Final Refit] (src/train.py, src/final_train.py)
   - HistGradientBoostingRegressor (RUL_capped=125) selected via lowest CV OOF MAE (20.344)
   - Refitted on all 100 official training engines -> Official Test MAE 12.543, R² 0.829
         │
         ▼
[5. Trusted Inference & Dashboard] (src/predict.py, app/streamlit_app.py)
   - Label-free validation, causal history replay, CSV/JSON batch scoring, 31+ pytest checks
        """.strip(),
        language="text",
    )

    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Modeling & Engineering Highlights")
        st.markdown(
            """
            - **Problem Statement:** Predict Remaining Useful Life (RUL in operating cycles) at an engine's latest observed cycle using only historical sensor snapshots.
            - **Dataset Structure:** `FD001` simulates a single operating condition (sea level) and single fault mode (High-Pressure Compressor degradation).
            - **Target Definition:** Raw RUL (`max_cycle - cycle`) vs. piecewise-capped RUL (`min(raw_rul, 125)`). Capping reflects the healthy constant-baseline plateau prior to fault onset.
            - **Model Selection:** `27` grouped CV experiments compared Dummy, Cycle-Only Linear, Ridge Regression, Random Forest, and HistGradientBoostingRegressor.
            - **Hyperparameters:** `learning_rate=0.08`, `max_iter=150`, `max_leaf_nodes=15`, `min_samples_leaf=30`, `l2_regularization=10.0`, `random_state=42`.
            """
        )

    with c2:
        st.subheader("Known Limitations & Safety Boundaries")
        st.markdown(
            """
            - **Single Regime & Fault Mode:** `FD001` does not cover varying flight altitudes/loads (`FD002`/`FD004`) or industrial diesel emission-reduction operating profiles.
            - **Point Estimates Only:** Outputs are deterministic point predictions without calibrated prediction intervals or failure probabilities.
            - **Capped-Target Ceiling:** Training with `cap = 125` reduces noise in healthy operation (`6.49` MAE within 30 cycles of failure) but underestimates engines whose true remaining life exceeds `100–125` cycles.
            - **Demonstration Categories Only:** `Critical <= 30`, `Watch 31–60`, `Healthy > 60` are illustrative thresholds for portfolio visualization, not certified maintenance instructions.
            """
        )
