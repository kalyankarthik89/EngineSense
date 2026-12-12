"""Fleet Overview page for EngineSense dashboard."""

from __future__ import annotations

import streamlit as st

from app.charts import (
    chart_category_distribution,
    chart_lowest_rul_watchlist,
    chart_rul_histogram,
)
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
    apply_whatif_categories,
    compute_fleet_kpis,
    filter_fleet_dataframe,
    load_csv_report,
    load_json_report,
)


def render(model_cfg: dict) -> None:
    render_page_header(
        "Fleet Overview",
        "Historical simulated test fleet health summary (NASA C-MAPSS FD001 — 100 test engines).",
    )
    render_disclaimer_banner(
        "<strong>Simulated Historical Dataset:</strong> Figures below summarize offline predictions on "
        "the historical NASA C-MAPSS FD001 test fleet (100 simulated turbofan engines, 13,096 records)—"
        "not a live industrial fleet or Rolls-Royce proprietary equipment. Risk categories are "
        "demonstration thresholds only, not certified maintenance recommendations."
    )

    preds_df, err = load_csv_report("reports/final_test_predictions.csv")
    metrics_json, _ = load_json_report("reports/final_test_metrics.json")

    if err or preds_df is None:
        st.error(
            f"Fleet predictions unavailable ({err}). Run `python -m src.final_evaluate` from the repository root."
        )
        return

    hc = model_cfg["health_categories"]
    default_crit = float(hc["critical_max_rul"])
    default_watch = float(hc["watch_max_rul"])

    if "fleet_crit_max" not in st.session_state:
        st.session_state["fleet_crit_max"] = default_crit
    if "fleet_watch_max" not in st.session_state:
        st.session_state["fleet_watch_max"] = default_watch

    with st.expander("Exploratory What-If Threshold Controls (Demonstration Only)", expanded=False):
        st.caption(
            "Adjusting thresholds below recalculates demonstration risk categories on the fly without "
            "changing predicted RUL values, the trained model, or saved official benchmark metrics."
        )
        c1, c2, c3 = st.columns([2, 2, 1])
        with c1:
            crit_val = st.number_input(
                "Critical max RUL (cycles)",
                min_value=0.0,
                max_value=200.0,
                step=5.0,
                key="fleet_crit_max",
            )
        with c2:
            watch_val = st.number_input(
                "Watch max RUL (cycles)",
                min_value=1.0,
                max_value=250.0,
                step=5.0,
                key="fleet_watch_max",
            )
        with c3:
            st.markdown("<div style='height:1.75rem;'></div>", unsafe_allow_html=True)
            if st.button("Reset to Default", key="reset_fleet_thresholds"):
                st.session_state["fleet_crit_max"] = default_crit
                st.session_state["fleet_watch_max"] = default_watch
                st.rerun()

        if watch_val <= crit_val:
            st.error("Watch threshold must be strictly greater than Critical threshold. Using frozen defaults.")
            crit_val, watch_val = default_crit, default_watch

    active_df = apply_whatif_categories(preds_df, crit_val, watch_val)
    is_custom = (crit_val != default_crit) or (watch_val != default_watch)
    if is_custom:
        st.info(
            f"Viewing exploratory what-if thresholds (Critical <= {crit_val:.0f}, "
            f"Watch <= {watch_val:.0f} cycles). Frozen defaults are <= {default_crit:.0f} / <= {default_watch:.0f}."
        )

    total_records = (
        int(metrics_json["test_dataset"]["n_rows"])
        if metrics_json and "test_dataset" in metrics_json
        else int(active_df["latest_cycle"].sum())
    )
    kpis = compute_fleet_kpis(active_df, total_sensor_records=total_records)

    row1 = st.columns(4)
    with row1[0]:
        render_kpi_card("Simulated Engines", f"{kpis['total_engines']}", "Official FD001 test fleet", NAVY)
    with row1[1]:
        render_kpi_card("Sensor Records", f"{kpis['total_records']:,}", "Observed test cycles", NAVY)
    with row1[2]:
        render_kpi_card("Mean / Median RUL", f"{kpis['mean_predicted_rul']:.1f} / {kpis['median_predicted_rul']:.1f}", "Predicted cycles", NAVY)
    with row1[3]:
        render_kpi_card("Min Predicted RUL", f"{kpis['min_predicted_rul']:.1f} cyc", "Most urgent engine", CRITICAL_RED)

    row2 = st.columns(3)
    with row2[0]:
        render_kpi_card("Predicted Healthy", f"{kpis['healthy_count']}", f"> {watch_val:.0f} predicted cycles", HEALTHY_GREEN)
    with row2[1]:
        render_kpi_card("Predicted Watch", f"{kpis['watch_count']}", f"{crit_val:.0f}–{watch_val:.0f} predicted cycles", WATCH_AMBER)
    with row2[2]:
        render_kpi_card("Predicted Critical", f"{kpis['critical_count']}", f"<= {crit_val:.0f} predicted cycles", CRITICAL_RED)

    st.markdown("---")
    c_left, c_right = st.columns(2)
    with c_left:
        st.altair_chart(chart_category_distribution(active_df), use_container_width=True)
    with c_right:
        st.altair_chart(chart_rul_histogram(active_df), use_container_width=True)

    st.altair_chart(chart_lowest_rul_watchlist(active_df, top_n=12), use_container_width=True)

    st.subheader("Searchable Fleet Predictions Table")
    f1, f2, f3 = st.columns([2, 2, 2])
    all_engines = sorted(active_df["engine_id"].astype(int).unique().tolist())
    with f1:
        selected_engines = st.multiselect("Filter Engine ID(s)", options=all_engines, default=[])
    with f2:
        selected_cats = st.multiselect(
            "Filter Category",
            options=["Critical", "Watch", "Healthy"],
            default=["Critical", "Watch", "Healthy"],
        )
    with f3:
        upper_bound = max(130.0, float(round(active_df["predicted_rul"].max() + 1, 0)))
        rul_min, rul_max = st.slider(
            "Predicted RUL Range (cycles)",
            min_value=0.0,
            max_value=upper_bound,
            value=(0.0, upper_bound),
            step=1.0,
        )

    filtered = filter_fleet_dataframe(
        active_df,
        engine_ids=selected_engines or None,
        categories=selected_cats,
        rul_range=(rul_min, rul_max),
    )

    display_cols = [
        "engine_id",
        "latest_cycle",
        "predicted_rul",
        "predicted_health_category",
        "model_version",
    ]
    st.caption(f"Showing {len(filtered)} of {len(active_df)} simulated test engines.")
    st.dataframe(
        filtered[display_cols].sort_values("predicted_rul").round({"predicted_rul": 2}),
        use_container_width=True,
        hide_index=True,
    )

    st.download_button(
        label="Download Filtered Fleet Predictions (CSV)",
        data=filtered[display_cols].to_csv(index=False).encode("utf-8"),
        file_name="enginesense_filtered_fleet_predictions.csv",
        mime="text/csv",
    )
