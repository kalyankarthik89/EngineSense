"""Batch Prediction Upload & Export page."""

from __future__ import annotations

import json
import time

import pandas as pd
import streamlit as st

from app.components import (
    CRITICAL_RED,
    HEALTHY_GREEN,
    NAVY,
    WATCH_AMBER,
    render_disclaimer_banner,
    render_kpi_card,
    render_page_header,
)
from app.data_service import (
    DEFAULT_MAX_UPLOAD_BYTES,
    DEFAULT_MAX_UPLOAD_ROWS,
    build_example_csv_bytes,
    compute_fleet_kpis,
    filter_fleet_dataframe,
    load_cached_final_model,
    load_official_test_dataset,
    parse_uploaded_sensor_file,
)
from src.predict import HEALTH_CATEGORY_DISCLAIMER, predict_last_cycle_rul
from src.schema import ALL_COLUMNS


def render(model_cfg: dict) -> None:
    render_page_header(
        "Batch Prediction",
        "Upload single-engine or fleet sensor histories (.txt or .csv) for validated RUL inference.",
    )
    render_disclaimer_banner(
        f"<strong>Trusted Local Inference Only:</strong> {HEALTH_CATEGORY_DISCLAIMER} "
        "Arbitrary model files (.joblib/.pkl) cannot be uploaded; predictions use the locally verified "
        "final model artifact and operate strictly without reference RUL labels."
    )

    pipeline, model_meta, model_err = load_cached_final_model()
    test_df, _, _ = load_official_test_dataset()

    if model_err or pipeline is None or model_meta is None:
        st.error(
            f"Trusted local model artifact unavailable ({model_err}). Recreate via:\n"
            "`python -m src.final_train && python -m src.final_evaluate`"
        )
        return

    with st.expander("Expected Input Schema & Downloadable Valid Example", expanded=False):
        st.markdown(
            f"- **Accepted formats:** C-MAPSS whitespace-delimited `.txt` (26 columns, no header) or `.csv` "
            f"with the exact 26 header columns below.\n"
            f"- **Requirements:** Complete history starting at `cycle = 1`, contiguous integer cycles per `engine_id`, "
            f"finite numeric sensors, no duplicate `(engine_id, cycle)` keys, and **no RUL target columns**.\n"
            f"- **Upload limits:** Max `{DEFAULT_MAX_UPLOAD_BYTES // (1024 * 1024)} MB` and `{DEFAULT_MAX_UPLOAD_ROWS:,}` rows."
        )
        st.code(", ".join(ALL_COLUMNS), language="text")
        if test_df is not None:
            st.download_button(
                label="Download Valid 2-Engine Example CSV",
                data=build_example_csv_bytes(test_df, engine_ids=(1, 3)),
                file_name="enginesense_example_input.csv",
                mime="text/csv",
            )

    hc = model_cfg["health_categories"]
    crit_max = float(hc["critical_max_rul"])
    watch_max = float(hc["watch_max_rul"])
    model_version = str(model_meta.get("artifact_format_version", "1.0.0"))

    uploaded = st.file_uploader(
        "Upload Sensor History File (.txt or .csv)",
        type=None,
        help="Upload C-MAPSS whitespace .txt or 26-column .csv sensor trajectories.",
    )

    if uploaded is None:
        st.info("Upload a `.txt` or `.csv` sensor trajectory file above, or download the 2-engine example CSV to test.")
        return

    raw_bytes = uploaded.getvalue()
    try:
        parsed_df = parse_uploaded_sensor_file(raw_bytes, uploaded.name)
    except Exception as exc:
        st.error(f"Input validation failed for `{uploaded.name}`: {exc}")
        st.session_state.pop("batch_result_df", None)
        return

    n_engines = int(parsed_df["engine_id"].nunique())
    st.success(
        f"Validated `{uploaded.name}`: **{len(parsed_df):,}** rows across **{n_engines}** engine(s)."
    )
    with st.expander("Preview Validated Input (First 10 Rows)", expanded=False):
        st.dataframe(parsed_df.head(10), use_container_width=True, hide_index=True)

    if st.button("Run Batch Prediction", type="primary"):
        t0 = time.perf_counter()
        preds_df = predict_last_cycle_rul(
            parsed_df,
            pipeline=pipeline,
            model_version=model_version,
            critical_max_rul=crit_max,
            watch_max_rul=watch_max,
            clip_non_negative=True,
        )
        runtime_sec = time.perf_counter() - t0
        st.session_state["batch_result_df"] = preds_df
        st.session_state["batch_result_meta"] = {
            "filename": uploaded.name,
            "n_input_rows": int(len(parsed_df)),
            "runtime_sec": runtime_sec,
            "model_version": model_version,
        }

    if "batch_result_df" not in st.session_state:
        return

    res_df: pd.DataFrame = st.session_state["batch_result_df"]
    res_meta: dict = st.session_state["batch_result_meta"]

    st.markdown("---")
    st.subheader(f"Batch Prediction Output (`{res_meta['filename']}`)")
    st.caption(
        f"Processed {res_meta['n_input_rows']:,} rows across {len(res_df)} engine(s) in "
        f"{res_meta['runtime_sec']:.4f}s."
    )

    kpis = compute_fleet_kpis(res_df, total_sensor_records=res_meta["n_input_rows"])
    k = st.columns(4)
    with k[0]:
        render_kpi_card("Engines Scored", f"{kpis['total_engines']}", f"{kpis['total_records']:,} records", NAVY)
    with k[1]:
        render_kpi_card("Healthy", f"{kpis['healthy_count']}", f"> {watch_max:.0f} cyc", HEALTHY_GREEN)
    with k[2]:
        render_kpi_card("Watch", f"{kpis['watch_count']}", f"{crit_max:.0f}–{watch_max:.0f} cyc", WATCH_AMBER)
    with k[3]:
        render_kpi_card("Critical", f"{kpis['critical_count']}", f"<= {crit_max:.0f} cyc", CRITICAL_RED)

    c1, c2 = st.columns(2)
    with c1:
        cat_filter = st.multiselect(
            "Filter Output Category",
            options=["Critical", "Watch", "Healthy"],
            default=["Critical", "Watch", "Healthy"],
            key="batch_cat_filter",
        )
    with c2:
        max_r = max(130.0, float(round(res_df["predicted_rul"].max() + 1, 0)))
        rul_bounds = st.slider("Filter Predicted RUL (cycles)", 0.0, max_r, (0.0, max_r), 1.0, key="batch_rul_filter")

    filtered_out = filter_fleet_dataframe(res_df, categories=cat_filter, rul_range=rul_bounds)
    st.dataframe(filtered_out.round({"predicted_rul": 2}), use_container_width=True, hide_index=True)

    d1, d2 = st.columns(2)
    with d1:
        st.download_button(
            label="Download Predictions (CSV)",
            data=filtered_out.to_csv(index=False).encode("utf-8"),
            file_name="enginesense_batch_predictions.csv",
            mime="text/csv",
        )
    with d2:
        json_bytes = json.dumps(
            {
                "disclaimer": HEALTH_CATEGORY_DISCLAIMER,
                "model_version": res_meta["model_version"],
                "n_engines": int(len(filtered_out)),
                "predictions": filtered_out.to_dict(orient="records"),
            },
            indent=2,
        ).encode("utf-8")
        st.download_button(
            label="Download Predictions (JSON)",
            data=json_bytes,
            file_name="enginesense_batch_predictions.json",
            mime="application/json",
        )
