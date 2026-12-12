"""Sensor Analytics page for raw signals, causal rolling features, and correlations."""

from __future__ import annotations

import altair as alt
import pandas as pd
import streamlit as st

from app.charts import chart_correlation_heatmap, chart_sensor_rolling_trends
from app.components import NAVY, render_disclaimer_banner, render_page_header
from app.data_service import compute_engine_sensor_features, load_official_test_dataset
from src.schema import SENSOR_COLUMNS, SENSOR_INFO_MAP

INFORMATIVE_SENSORS = [
    "s2_T24",
    "s3_T30",
    "s4_T50",
    "s7_P30",
    "s8_Nf",
    "s9_Nc",
    "s11_Ps30",
    "s12_phi",
    "s13_NRf",
    "s14_NRc",
    "s15_BPR",
    "s17_htBleed",
    "s20_W31",
    "s21_W32",
]


def render() -> None:
    render_page_header(
        "Sensor Analytics",
        "Inspect physical sensor channels, causal rolling statistics, lags/deltas, slopes, and correlations.",
    )
    render_disclaimer_banner(
        "<strong>Signal & Correlation Note:</strong> Sensor labels and units follow Saxena et al. (2008) "
        "C-MAPSS documentation (<code>src/schema.py</code>). Correlation heatmaps capture linear statistical "
        "association across operating cycles and do <strong>not</strong> establish physical causation."
    )

    test_df, _, err = load_official_test_dataset()
    if err or test_df is None:
        st.error(f"Dataset unavailable: {err}")
        return

    c1, c2, c3 = st.columns([2, 1, 2])
    with c1:
        sensor_col = st.selectbox(
            "Select Sensor Channel",
            options=SENSOR_COLUMNS,
            index=SENSOR_COLUMNS.index("s11_Ps30"),
            format_func=lambda s: f"{s} — {SENSOR_INFO_MAP[s].description} ({SENSOR_INFO_MAP[s].unit})",
        )
    engine_ids = sorted(test_df["engine_id"].astype(int).unique().tolist())
    with c2:
        primary_eid = st.selectbox("Primary Engine ID", options=engine_ids, index=2)
    with c3:
        compare_eids = st.multiselect(
            "Compare Engines",
            options=engine_ids,
            default=[primary_eid, engine_ids[15], engine_ids[30]],
            max_selections=5,
        )

    meta = SENSOR_INFO_MAP[sensor_col]
    st.info(
        f"**Channel:** `{meta.col_name}` (`{meta.symbol}`) — {meta.description} | "
        f"**Documented Unit:** `{meta.unit}`. Trailing rolling means (`w=5, 10, 20`) suppress cycle-to-cycle "
        "measurement noise while rolling standard deviation and 10-cycle OLS slope surface accelerating drift."
    )

    feat_df = compute_engine_sensor_features(test_df, engine_ids=[primary_eid], sensor_col=sensor_col)
    st.altair_chart(
        chart_sensor_rolling_trends(feat_df, sensor_col, meta.unit, primary_eid),
        use_container_width=True,
    )

    d1, d2 = st.columns(2)
    with d1:
        std_chart = (
            alt.Chart(
                feat_df.melt(
                    id_vars=["cycle"],
                    value_vars=[
                        f"{sensor_col}_roll_std_5",
                        f"{sensor_col}_roll_std_10",
                        f"{sensor_col}_roll_std_20",
                    ],
                    var_name="window",
                    value_name="std_val",
                )
            )
            .mark_line(strokeWidth=1.8)
            .encode(
                x=alt.X("cycle:Q", title="Operating Cycle"),
                y=alt.Y("std_val:Q", title=f"Rolling Std ({meta.unit})"),
                color=alt.Color("window:N", title="Rolling Std Window"),
                tooltip=["cycle:Q", "window:N", alt.Tooltip("std_val:Q", format=".4f")],
            )
            .properties(title=f"Engine {primary_eid}: Causal Rolling Standard Deviations", height=290)
        )
        st.altair_chart(std_chart, use_container_width=True)

    with d2:
        slope_diff_chart = (
            alt.Chart(
                feat_df.melt(
                    id_vars=["cycle"],
                    value_vars=[
                        f"{sensor_col}_diff_1",
                        f"{sensor_col}_diff_5",
                        f"{sensor_col}_roll_slope_10",
                    ],
                    var_name="metric",
                    value_name="delta",
                )
            )
            .mark_line(strokeWidth=1.7)
            .encode(
                x=alt.X("cycle:Q", title="Operating Cycle"),
                y=alt.Y("delta:Q", title=f"Change / Slope ({meta.unit})"),
                color=alt.Color("metric:N", title="Feature"),
                tooltip=["cycle:Q", "metric:N", alt.Tooltip("delta:Q", format=".4f")],
            )
            .properties(title=f"Engine {primary_eid}: Causal Lags/Diffs & 10-Cycle Slope", height=290)
        )
        st.altair_chart(slope_diff_chart, use_container_width=True)

    st.subheader("Cross-Engine Trajectory Comparison")
    scale_mode = st.radio(
        "Display Scale",
        options=["Original Sensor Units", "Standardized (Z-Score per Engine)"],
        horizontal=True,
    )
    comp_ids = compare_eids or [primary_eid]
    comp_df = test_df[test_df["engine_id"].isin(comp_ids)][["engine_id", "cycle", sensor_col]].copy()
    if scale_mode == "Standardized (Z-Score per Engine)":
        comp_df["plot_val"] = comp_df.groupby("engine_id")[sensor_col].transform(
            lambda s: (s - s.mean()) / s.std(ddof=1) if s.std(ddof=1) > 0 else 0.0
        )
        y_label = f"Standardized {sensor_col} (z-score)"
    else:
        comp_df["plot_val"] = comp_df[sensor_col]
        y_label = f"{sensor_col} ({meta.unit})"

    comp_df["engine_label"] = comp_df["engine_id"].map(lambda x: f"Engine {x}")
    comp_chart = (
        alt.Chart(comp_df)
        .mark_line(strokeWidth=2.0)
        .encode(
            x=alt.X("cycle:Q", title="Operating Cycle"),
            y=alt.Y("plot_val:Q", scale=alt.Scale(zero=False), title=y_label),
            color=alt.Color("engine_label:N", title="Engine"),
            tooltip=["engine_label:N", "cycle:Q", alt.Tooltip("plot_val:Q", format=".4f")],
        )
        .properties(title=f"Cross-Engine Comparison — {sensor_col} ({scale_mode})", height=310)
    )
    st.altair_chart(comp_chart, use_container_width=True)

    st.subheader("Sensor Correlation Heatmap")
    corr_matrix = test_df[INFORMATIVE_SENSORS].corr()
    st.altair_chart(chart_correlation_heatmap(corr_matrix), use_container_width=True)
