"""Interactive Altair chart builders using EngineSense's industrial palette."""

from __future__ import annotations

import altair as alt
import numpy as np
import pandas as pd

from app.components import CRITICAL_RED, HEALTHY_GREEN, NAVY, SLATE, WATCH_AMBER


def _base_config(chart: alt.Chart) -> alt.Chart:
    return (
        chart.configure_axis(labelColor="#334155", titleColor="#0F2942", gridColor="#E2E8F0")
        .configure_title(color="#0F2942", fontSize=14, anchor="start")
        .configure_legend(labelColor="#334155", titleColor="#0F2942")
    )


def chart_category_distribution(df: pd.DataFrame) -> alt.Chart:
    order = ["Critical", "Watch", "Healthy"]
    counts = (
        df["predicted_health_category"]
        .value_counts()
        .reindex(order, fill_value=0)
        .rename_axis("category")
        .reset_index(name="engines")
    )
    color_scale = alt.Scale(
        domain=order,
        range=[CRITICAL_RED, WATCH_AMBER, HEALTHY_GREEN],
    )
    chart = (
        alt.Chart(counts)
        .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
        .encode(
            x=alt.X("category:N", sort=order, title="Demonstration Health Category"),
            y=alt.Y("engines:Q", title="Engine Count"),
            color=alt.Color("category:N", scale=color_scale, legend=None),
            tooltip=[
                alt.Tooltip("category:N", title="Category"),
                alt.Tooltip("engines:Q", title="Engines"),
            ],
        )
        .properties(title="Health Category Distribution", height=300)
    )
    return _base_config(chart)


def chart_rul_histogram(df: pd.DataFrame) -> alt.Chart:
    chart = (
        alt.Chart(df)
        .mark_bar(color=NAVY, opacity=0.88, cornerRadiusTopLeft=3, cornerRadiusTopRight=3)
        .encode(
            x=alt.X("predicted_rul:Q", bin=alt.Bin(maxbins=18), title="Predicted RUL (cycles)"),
            y=alt.Y("count():Q", title="Engine Count"),
            tooltip=[
                alt.Tooltip("predicted_rul:Q", bin=alt.Bin(maxbins=18), title="RUL Bin (cycles)"),
                alt.Tooltip("count():Q", title="Engines"),
            ],
        )
        .properties(title="Predicted RUL Distribution (cycles)", height=300)
    )
    return _base_config(chart)


def chart_lowest_rul_watchlist(df: pd.DataFrame, top_n: int = 12) -> alt.Chart:
    sub = df.sort_values("predicted_rul").head(top_n).copy()
    sub["engine_label"] = sub["engine_id"].map(lambda x: f"Engine {x}")
    color_scale = alt.Scale(
        domain=["Critical", "Watch", "Healthy"],
        range=[CRITICAL_RED, WATCH_AMBER, HEALTHY_GREEN],
    )
    chart = (
        alt.Chart(sub)
        .mark_bar(cornerRadiusTopRight=4, cornerRadiusBottomRight=4)
        .encode(
            y=alt.Y(
                "engine_label:N",
                sort=alt.EncodingSortField("predicted_rul", order="ascending"),
                title="Engine",
                axis=alt.Axis(labelOverlap=False),
            ),
            x=alt.X("predicted_rul:Q", title="Predicted RUL (cycles)"),
            color=alt.Color("predicted_health_category:N", scale=color_scale, title="Category"),
            tooltip=[
                alt.Tooltip("engine_id:Q", title="Engine ID"),
                alt.Tooltip("latest_cycle:Q", title="Latest Cycle"),
                alt.Tooltip("predicted_rul:Q", format=".2f", title="Predicted RUL (cyc)"),
                alt.Tooltip("predicted_health_category:N", title="Category"),
            ],
        )
        .properties(title=f"Lowest Predicted RUL Engines (Top {len(sub)})", height=320)
    )
    return _base_config(chart)


def chart_engine_replay_rul(
    replay_df: pd.DataFrame,
    selected_cycle: int,
    critical_max: float,
    watch_max: float,
) -> alt.Chart:
    line = (
        alt.Chart(replay_df)
        .mark_line(color=NAVY, strokeWidth=2.4)
        .encode(
            x=alt.X("cycle:Q", title="Observed Operating Cycle"),
            y=alt.Y("predicted_rul:Q", title="Causal Predicted RUL (cycles)"),
            tooltip=[
                alt.Tooltip("cycle:Q", title="Cycle"),
                alt.Tooltip("predicted_rul:Q", format=".2f", title="Predicted RUL (cyc)"),
            ],
        )
    )
    points = (
        alt.Chart(replay_df.tail(1))
        .mark_point(color=CRITICAL_RED, size=90, filled=True)
        .encode(x="cycle:Q", y="predicted_rul:Q")
    )
    rules_df = pd.DataFrame(
        [
            {"y": critical_max, "Threshold": f"Critical <= {critical_max:.0f}"},
            {"y": watch_max, "Threshold": f"Watch <= {watch_max:.0f}"},
        ]
    )
    rules = (
        alt.Chart(rules_df)
        .mark_rule(strokeDash=[5, 4], strokeWidth=1.4)
        .encode(
            y="y:Q",
            color=alt.Color(
                "Threshold:N",
                scale=alt.Scale(
                    domain=[f"Critical <= {critical_max:.0f}", f"Watch <= {watch_max:.0f}"],
                    range=[CRITICAL_RED, WATCH_AMBER],
                ),
                legend=alt.Legend(title="Demo Thresholds"),
            ),
        )
    )
    chart = (line + points + rules).properties(
        title=f"Causal Historical RUL Prediction Trajectory (Observed Cycles 1–{selected_cycle})",
        height=330,
    )
    return _base_config(chart)


def chart_sensor_rolling_trends(
    feat_df: pd.DataFrame,
    sensor_col: str,
    unit: str,
    engine_id: int,
) -> alt.Chart:
    melted = feat_df.melt(
        id_vars=["cycle"],
        value_vars=[
            sensor_col,
            f"{sensor_col}_roll_mean_5",
            f"{sensor_col}_roll_mean_10",
            f"{sensor_col}_roll_mean_20",
        ],
        var_name="series",
        value_name="value",
    )
    label_map = {
        sensor_col: "Raw Sensor",
        f"{sensor_col}_roll_mean_5": "Rolling Mean (w=5)",
        f"{sensor_col}_roll_mean_10": "Rolling Mean (w=10)",
        f"{sensor_col}_roll_mean_20": "Rolling Mean (w=20)",
    }
    melted["series_label"] = melted["series"].map(label_map)
    chart = (
        alt.Chart(melted)
        .mark_line(strokeWidth=2.0)
        .encode(
            x=alt.X("cycle:Q", title="Operating Cycle"),
            y=alt.Y("value:Q", scale=alt.Scale(zero=False), title=f"{sensor_col} ({unit})"),
            color=alt.Color(
                "series_label:N",
                scale=alt.Scale(
                    domain=["Raw Sensor", "Rolling Mean (w=5)", "Rolling Mean (w=10)", "Rolling Mean (w=20)"],
                    range=["#94A3B8", "#0284C7", "#D97706", NAVY],
                ),
                title="Signal",
            ),
            tooltip=[
                alt.Tooltip("cycle:Q", title="Cycle"),
                alt.Tooltip("series_label:N", title="Series"),
                alt.Tooltip("value:Q", format=".4f", title=f"Value ({unit})"),
            ],
        )
        .properties(title=f"Engine {engine_id}: Raw & Causal Rolling Means ({sensor_col})", height=320)
    )
    return _base_config(chart)


def chart_actual_vs_predicted(preds_df: pd.DataFrame) -> alt.Chart:
    max_val = float(max(preds_df["actual_rul"].max(), preds_df["predicted_rul"].max()) + 8)
    parity_df = pd.DataFrame({"x": [0.0, max_val], "y": [0.0, max_val]})
    parity = (
        alt.Chart(parity_df)
        .mark_line(color="#334155", strokeDash=[5, 4], strokeWidth=1.5)
        .encode(x="x:Q", y="y:Q")
    )
    pts = (
        alt.Chart(preds_df)
        .mark_circle(size=70, opacity=0.85, stroke="#0F172A", strokeWidth=0.6)
        .encode(
            x=alt.X("actual_rul:Q", title="Actual Official RUL (cycles)"),
            y=alt.Y("predicted_rul:Q", title="Predicted RUL (cycles)"),
            color=alt.Color(
                "signed_error:Q",
                scale=alt.Scale(scheme="redblue", domain=[-45, 45], reverse=True),
                title="Signed Error",
            ),
            tooltip=[
                alt.Tooltip("engine_id:Q", title="Engine ID"),
                alt.Tooltip("latest_cycle:Q", title="Latest Cycle"),
                alt.Tooltip("actual_rul:Q", title="Actual RUL (cyc)"),
                alt.Tooltip("predicted_rul:Q", format=".2f", title="Predicted RUL (cyc)"),
                alt.Tooltip("signed_error:Q", format="+.2f", title="Signed Error (cyc)"),
            ],
        )
    )
    chart = (parity + pts).properties(
        title="Official Test Set (n=100): Actual vs. Predicted RUL", height=360
    )
    return _base_config(chart)


def chart_residual_histogram(preds_df: pd.DataFrame) -> alt.Chart:
    hist = (
        alt.Chart(preds_df)
        .mark_bar(color=SLATE, opacity=0.85, cornerRadiusTopLeft=3, cornerRadiusTopRight=3)
        .encode(
            x=alt.X("signed_error:Q", bin=alt.Bin(maxbins=18), title="Signed Error = Predicted - Actual (cycles)"),
            y=alt.Y("count():Q", title="Engine Count"),
            tooltip=[
                alt.Tooltip("signed_error:Q", bin=alt.Bin(maxbins=18), title="Error Bin (cyc)"),
                alt.Tooltip("count():Q", title="Engines"),
            ],
        )
    )
    zero_rule = alt.Chart(pd.DataFrame({"x": [0.0]})).mark_rule(color=CRITICAL_RED, strokeDash=[4, 4], strokeWidth=1.6).encode(x="x:Q")
    chart = (hist + zero_rule).properties(title="Official Test Residual Distribution (n=100)", height=360)
    return _base_config(chart)


def chart_correlation_heatmap(corr_matrix: pd.DataFrame) -> alt.Chart:
    corr_long = (
        corr_matrix.reset_index()
        .melt(id_vars="index", var_name="sensor_y", value_name="correlation")
        .rename(columns={"index": "sensor_x"})
    )
    chart = (
        alt.Chart(corr_long)
        .mark_rect()
        .encode(
            x=alt.X("sensor_x:N", title="Sensor"),
            y=alt.Y("sensor_y:N", title="Sensor"),
            color=alt.Color(
                "correlation:Q",
                scale=alt.Scale(scheme="redblue", domain=[-1, 1], reverse=True),
                title="Pearson r",
            ),
            tooltip=[
                alt.Tooltip("sensor_x:N", title="Sensor X"),
                alt.Tooltip("sensor_y:N", title="Sensor Y"),
                alt.Tooltip("correlation:Q", format=".3f", title="Pearson r"),
            ],
        )
        .properties(title="Informative Sensor Correlation Heatmap (Official Test History)", height=420)
    )
    return _base_config(chart)
