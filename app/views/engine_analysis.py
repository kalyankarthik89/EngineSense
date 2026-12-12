"""Individual Engine Analysis & Causal Historical Replay page."""

from __future__ import annotations

import streamlit as st

from app.charts import chart_engine_replay_rul, chart_sensor_rolling_trends
from app.components import (
    CATEGORY_COLORS,
    NAVY,
    render_category_badge,
    render_disclaimer_banner,
    render_kpi_card,
    render_page_header,
)
from app.data_service import (
    compute_engine_sensor_features,
    compute_historical_engine_replay,
    load_cached_final_model,
    load_official_test_dataset,
)
from src.schema import SENSOR_INFO_MAP


def render(model_cfg: dict) -> None:
    render_page_header(
        "Individual Engine Analysis",
        "Cycle-by-cycle causal RUL replay and sensor history inspection for simulated FD001 test engines.",
    )
    render_disclaimer_banner(
        "<strong>Causal Replay Guarantee:</strong> Moving the operating cycle slider truncates engine history "
        "strictly to cycles &le; the selected cycle before feature engineering and inference. Future sensor "
        "readings never influence earlier predictions."
    )

    pipeline, model_meta, model_err = load_cached_final_model()
    test_df, rul_df, data_err = load_official_test_dataset()

    if data_err or test_df is None:
        st.error(f"Official test dataset unavailable: {data_err}")
        return
    if model_err or pipeline is None or model_meta is None:
        st.error(
            f"Trusted final model unavailable ({model_err}). Recreate via:\n"
            "`python -m src.final_train && python -m src.final_evaluate`"
        )
        return

    hc = model_cfg["health_categories"]
    crit_max = float(hc["critical_max_rul"])
    watch_max = float(hc["watch_max_rul"])
    model_version = str(model_meta.get("artifact_format_version", "1.0.0"))

    engine_ids = sorted(test_df["engine_id"].astype(int).unique().tolist())
    c1, c2 = st.columns([1, 2])
    with c1:
        selected_eid = st.selectbox("Select Test Engine ID", options=engine_ids, index=2)
    eng_full = test_df[test_df["engine_id"] == selected_eid].sort_values("cycle")
    max_obs_cycle = int(eng_full["cycle"].max())

    with c2:
        replay_cycle = st.slider(
            "Historical Replay Cutoff Cycle (uses only cycles 1..selected)",
            min_value=1,
            max_value=max_obs_cycle,
            value=max_obs_cycle,
            step=1,
        )

    replay_df, summary_df = compute_historical_engine_replay(
        test_df,
        engine_id=selected_eid,
        max_cycle=replay_cycle,
        pipeline=pipeline,
        model_version=model_version,
        critical_max_rul=crit_max,
        watch_max_rul=watch_max,
    )
    row = summary_df.iloc[0]
    cat = str(row["predicted_health_category"])

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_kpi_card("Engine ID", f"Engine {int(row['engine_id'])}", f"Model v{row['model_version']}", NAVY)
    with k2:
        render_kpi_card("Observed Cycle", f"{int(row['latest_cycle'])} / {max_obs_cycle}", "Causal history cutoff", NAVY)
    with k3:
        render_kpi_card("Predicted RUL", f"{float(row['predicted_rul']):.1f} cyc", "Remaining useful life", CATEGORY_COLORS.get(cat, NAVY))
    with k4:
        render_kpi_card("Demo Category", cat, f"<= {crit_max:.0f} Critical | <= {watch_max:.0f} Watch", CATEGORY_COLORS.get(cat, NAVY))

    st.markdown(
        f"**Selected Status:** {render_category_badge(cat)} &nbsp; "
        f"*(Observed Sensor Timeline: Cycles 1–{replay_cycle}; Predicted Future Life: ~{float(row['predicted_rul']):.1f} cycles)*",
        unsafe_allow_html=True,
    )

    st.altair_chart(
        chart_engine_replay_rul(replay_df, replay_cycle, crit_max, watch_max),
        use_container_width=True,
    )

    selected_sensors = list(model_meta["feature_configuration"]["selected_sensors"])
    default_sensor = "s11_Ps30" if "s11_Ps30" in selected_sensors else selected_sensors[0]
    sensor_choice = st.selectbox(
        "Inspect Observed Sensor History",
        options=selected_sensors,
        index=selected_sensors.index(default_sensor),
        format_func=lambda s: f"{s} — {SENSOR_INFO_MAP[s].description} ({SENSOR_INFO_MAP[s].unit})",
    )
    sensor_feat_df = compute_engine_sensor_features(
        replay_df, engine_ids=[selected_eid], sensor_col=sensor_choice
    )
    meta = SENSOR_INFO_MAP[sensor_choice]
    st.altair_chart(
        chart_sensor_rolling_trends(sensor_feat_df, sensor_choice, meta.unit, selected_eid),
        use_container_width=True,
    )

    if rul_df is not None:
        with st.expander("Retrospective Benchmark Ground Truth (Unavailable During Real Inference)", expanded=False):
            st.warning(
                "Reference RUL labels from `RUL_FD001.txt` are shown strictly for retrospective offline "
                "benchmarking at the final observed cycle and are never passed to the model."
            )
            true_end_rul = int(rul_df.loc[rul_df["engine_id"] == selected_eid, "actual_rul"].iloc[0])
            implied_rul_at_replay = true_end_rul + (max_obs_cycle - replay_cycle)
            signed_err = float(row["predicted_rul"]) - implied_rul_at_replay
            st.write(
                f"- **Actual Remaining Cycles at Cycle {replay_cycle}:** `{implied_rul_at_replay}` cycles "
                f"(`{true_end_rul}` at final test cycle `{max_obs_cycle}`)\n"
                f"- **Model Predicted RUL:** `{float(row['predicted_rul']):.2f}` cycles\n"
                f"- **Signed Error (Predicted - Actual):** `{signed_err:+.2f}` cycles"
            )
