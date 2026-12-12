"""Model Evaluation page covering CV, Held-Out Validation, and Official Test Benchmark."""

from __future__ import annotations

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from app.charts import chart_actual_vs_predicted, chart_residual_histogram
from app.components import CRITICAL_RED, HEALTHY_GREEN, NAVY, SLATE, WATCH_AMBER, render_disclaimer_banner, render_kpi_card, render_page_header
from app.data_service import load_csv_report, load_json_report


def render() -> None:
    render_page_header(
        "Model Evaluation & Benchmarks",
        "Strict partition-separated performance across 5-fold CV, 20-engine holdout, and 100-engine official test.",
    )
    render_disclaimer_banner(
        "<strong>Evaluation Integrity:</strong> Cross-validation (80 engines), held-out validation (20 engines), "
        "and official test results (100 separate test engines) are presented separately and never mixed. "
        "R² measures regression variance explained (not classification accuracy), and feature importance reflects "
        "predictive association rather than physical causation."
    )

    tab_cv, tab_holdout, tab_test = st.tabs(
        [
            "A. 5-Fold Grouped CV (80 Engines)",
            "B. Held-Out Validation (20 Engines)",
            "C. Official Test Benchmark (100 Engines)",
        ]
    )

    with tab_cv:
        comp_df, err_comp = load_csv_report("reports/model_comparison.csv")
        fold_df, _ = load_csv_report("reports/cv_fold_results.csv")
        ablation_df, _ = load_csv_report("reports/ablation_results.csv")

        if err_comp or comp_df is None:
            st.error(f"CV report unavailable: {err_comp}")
        else:
            st.subheader("Stage 1 Model & Hyperparameter Comparison (RUL_raw Endpoints, n=80)")
            stage1 = comp_df[comp_df["stage"] == "stage1_benchmark"].sort_values("oof_mae")
            cv_chart = (
                alt.Chart(stage1)
                .mark_bar(cornerRadiusTopRight=3, cornerRadiusBottomRight=3)
                .encode(
                    y=alt.Y("experiment_name:N", sort=alt.EncodingSortField("oof_mae", order="ascending"), title="Experiment"),
                    x=alt.X("oof_mae:Q", title="5-Fold OOF Endpoint MAE (cycles)"),
                    color=alt.Color("family:N", title="Model Family"),
                    tooltip=[
                        "experiment_name:N",
                        "family:N",
                        alt.Tooltip("oof_mae:Q", format=".3f", title="OOF MAE"),
                        alt.Tooltip("oof_rmse:Q", format=".3f", title="OOF RMSE"),
                        alt.Tooltip("oof_r2:Q", format=".3f", title="OOF R²"),
                        alt.Tooltip("oof_nasa_mean:Q", format=".2f", title="NASA Mean"),
                    ],
                )
                .properties(height=360)
            )
            st.altair_chart(cv_chart, use_container_width=True)
            st.dataframe(
                stage1[
                    ["experiment_name", "family", "n_features", "oof_mae", "oof_rmse", "oof_r2", "oof_nasa_mean", "fold_mae_std"]
                ].round(3),
                use_container_width=True,
                hide_index=True,
            )

            if fold_df is not None:
                st.subheader("Fold-Level Variability (Selected CV Winner Across 5 GroupKFold Folds)")
                winner_folds = fold_df[fold_df["experiment_name"] == "hgb_lr008_it150_l15_reg10__capped125"]
                if not winner_folds.empty:
                    st.dataframe(
                        winner_folds[["fold", "n_fit_engines", "n_val_engines", "mae", "rmse", "r2", "mean_signed_error", "nasa_score_mean"]].round(3),
                        use_container_width=True,
                        hide_index=True,
                    )

            if ablation_df is not None:
                st.subheader("Structured Ablations: Feature Mode & Raw vs. Capped (125) RUL")
                c1, c2 = st.columns(2)
                with c1:
                    exp_a = ablation_df[ablation_df["ablation_group"] == "ExpA_FeatureEngineering"]
                    st.markdown("**Experiment A — Feature Engineering (RUL_raw)**")
                    st.dataframe(
                        exp_a[["experiment_name", "family", "feature_mode", "n_features", "oof_mae", "oof_rmse"]].round(3),
                        use_container_width=True,
                        hide_index=True,
                    )
                with c2:
                    exp_b = ablation_df[ablation_df["ablation_group"] == "ExpB_TargetCap"]
                    st.markdown("**Experiment B — Raw vs. Capped (125) Target (Evaluated on Raw RUL)**")
                    st.dataframe(
                        exp_b[["experiment_name", "family", "target_mode", "oof_mae", "oof_rmse", "oof_r2", "oof_mae_vs_capped_ref"]].round(3),
                        use_container_width=True,
                        hide_index=True,
                    )

    with tab_holdout:
        val_meta, err_vm = load_json_report("models/model_metadata.json")
        multi_df, _ = load_csv_report("reports/validation_multi_cutoff_metrics.csv")
        val_preds, _ = load_csv_report("reports/validation_predictions.csv")

        if err_vm or val_meta is None:
            st.error(f"Held-out validation metadata unavailable: {err_vm}")
        else:
            hm = val_meta["holdout_metrics_20_engines"]
            k = st.columns(4)
            with k[0]:
                render_kpi_card("Held-Out MAE", f"{hm['mae']:.3f} cyc", "20 validation endpoints", NAVY)
            with k[1]:
                render_kpi_card("Held-Out RMSE", f"{hm['rmse']:.3f} cyc", "20 validation endpoints", NAVY)
            with k[2]:
                render_kpi_card("Held-Out R²", f"{hm['r2']:.3f}", "Variance explained", NAVY)
            with k[3]:
                render_kpi_card("Mean Signed Error", f"{hm['mean_signed_error']:+.3f} cyc", f"Overest: {hm['overestimation_rate']*100:.0f}%", WATCH_AMBER)

            if multi_df is not None:
                st.subheader("Secondary Multi-Cutoff Lifecycle Performance (20 Engines per Stage)")
                stage_chart = (
                    alt.Chart(
                        multi_df.assign(stage_pct=(multi_df["lifecycle_fraction"] * 100).astype(int).astype(str) + "%")
                    )
                    .mark_bar(color=NAVY)
                    .encode(
                        x=alt.X("stage_pct:N", sort=["25%", "50%", "75%", "90%"], title="Observed Lifecycle Fraction"),
                        y=alt.Y("mae:Q", title="MAE (cycles)"),
                        tooltip=["stage_pct:N", alt.Tooltip("mae:Q", format=".2f"), alt.Tooltip("rmse:Q", format=".2f"), alt.Tooltip("mean_signed_error:Q", format="+.2f")],
                    )
                    .properties(height=280)
                )
                st.altair_chart(stage_chart, use_container_width=True)
                st.dataframe(
                    multi_df[["lifecycle_fraction", "n_samples", "mae", "rmse", "r2", "mean_signed_error", "nasa_score_mean"]].round(3),
                    use_container_width=True,
                    hide_index=True,
                )
            if val_preds is not None:
                with st.expander("Held-Out 20-Engine Endpoint Predictions Table"):
                    st.dataframe(val_preds.round(3), use_container_width=True, hide_index=True)

    with tab_test:
        test_metrics, err_tm = load_json_report("reports/final_test_metrics.json")
        test_preds, err_tp = load_csv_report("reports/final_test_predictions.csv")
        base_df, _ = load_csv_report("reports/final_baseline_comparison.csv")
        band_df, _ = load_csv_report("reports/final_rul_band_metrics.csv")
        feat_imp, _ = load_csv_report("reports/feature_importance.csv")
        sensor_imp, _ = load_csv_report("reports/sensor_importance.csv")

        if err_tm or test_metrics is None or err_tp or test_preds is None:
            st.error("Official test evaluation reports unavailable. Run `python -m src.final_evaluate`.")
            return

        m = test_metrics["official_raw_rul_metrics"]
        r1 = st.columns(4)
        with r1[0]:
            render_kpi_card("Official Test MAE", f"{m['mae']:.3f} cyc", f"Median AE: {m['median_ae']:.3f} cyc", NAVY)
        with r1[1]:
            render_kpi_card("Official Test RMSE", f"{m['rmse']:.3f} cyc", "100 test endpoints", NAVY)
        with r1[2]:
            render_kpi_card("Official Test R²", f"{m['r2']:.3f}", "Variance explained", NAVY)
        with r1[3]:
            render_kpi_card("NASA PHM Total / Mean", f"{m['nasa_score_total']:.1f} / {m['nasa_score_mean']:.2f}", "Asymmetric late penalty", NAVY)

        r2 = st.columns(3)
        with r2[0]:
            render_kpi_card("Mean Signed Error", f"{m['mean_signed_error']:+.3f} cyc", "Predicted - Actual", SLATE)
        with r2[1]:
            render_kpi_card("Overestimation Rate", f"{m['overestimation_rate']*100:.1f}%", "Late failure warning (d > 0)", WATCH_AMBER)
        with r2[2]:
            render_kpi_card("Underestimation Rate", f"{m['underestimation_rate']*100:.1f}%", "Conservative early warning (d < 0)", HEALTHY_GREEN)

        if base_df is not None:
            st.subheader("Official Test Baseline Comparison (100-Engine Refits)")
            dummy_red = float(base_df.loc[base_df["model_name"].str.contains("Dummy"), "final_model_relative_mae_reduction_pct"].iloc[0])
            cycle_red = float(base_df.loc[base_df["model_name"].str.contains("Cycle-Only"), "final_model_relative_mae_reduction_pct"].iloc[0])
            st.success(
                f"Calculated MAE Reduction: **{dummy_red:.2f}%** vs. Dummy Median baseline and "
                f"**{cycle_red:.2f}%** vs. Cycle-Only Linear baseline."
            )
            base_chart = (
                alt.Chart(base_df)
                .mark_bar(color=NAVY)
                .encode(
                    x=alt.X("model_name:N", sort=alt.EncodingSortField("mae", order="descending"), title="Model"),
                    y=alt.Y("mae:Q", title="Official Test MAE (cycles)"),
                    tooltip=["model_name:N", alt.Tooltip("mae:Q", format=".3f"), alt.Tooltip("rmse:Q", format=".3f"), alt.Tooltip("nasa_score_mean:Q", format=".2f")],
                )
                .properties(height=270)
            )
            st.altair_chart(base_chart, use_container_width=True)
            st.dataframe(
                base_df[["model_name", "mae", "median_ae", "rmse", "r2", "mean_signed_error", "nasa_score_total", "final_model_relative_mae_reduction_pct"]].round(3),
                use_container_width=True,
                hide_index=True,
            )

        c1, c2 = st.columns(2)
        with c1:
            st.altair_chart(chart_actual_vs_predicted(test_preds), use_container_width=True)
        with c2:
            st.altair_chart(chart_residual_histogram(test_preds), use_container_width=True)

        c3, c4 = st.columns(2)
        with c3:
            if band_df is not None:
                band_chart = (
                    alt.Chart(band_df)
                    .mark_bar(color=NAVY)
                    .encode(
                        x=alt.X("rul_band:N", sort=["0-30 cycles", "31-60 cycles", "61-100 cycles", ">100 cycles"], title="Actual Official RUL Range"),
                        y=alt.Y("mae:Q", title="MAE (cycles)"),
                        tooltip=["rul_band:N", "n_engines:Q", alt.Tooltip("mae:Q", format=".3f"), alt.Tooltip("mean_signed_error:Q", format="+.3f")],
                    )
                    .properties(title="Error by True-RUL Range (n=100)", height=300)
                )
                st.altair_chart(band_chart, use_container_width=True)
        with c4:
            tp = test_preds.copy()
            tp["timing"] = np.where(tp["signed_error"] < 0, "Early (d < 0)", "Late (d >= 0)")
            pen_chart = (
                alt.Chart(tp)
                .mark_circle(size=60, opacity=0.8)
                .encode(
                    x=alt.X("signed_error:Q", title="Signed Error (cycles)"),
                    y=alt.Y("nasa_penalty:Q", title="NASA Asymmetric Penalty"),
                    color=alt.Color(
                        "timing:N",
                        scale=alt.Scale(domain=["Early (d < 0)", "Late (d >= 0)"], range=[HEALTHY_GREEN, CRITICAL_RED]),
                        title="Prediction Timing",
                    ),
                    tooltip=["engine_id:Q", alt.Tooltip("signed_error:Q", format="+.2f"), alt.Tooltip("nasa_penalty:Q", format=".2f")],
                )
                .properties(title="Early vs. Late Prediction Asymmetric Penalties", height=300)
            )
            st.altair_chart(pen_chart, use_container_width=True)

        if feat_imp is not None and sensor_imp is not None:
            st.subheader("Model Interpretability (Predictive Association, Not Physical Causation)")
            i1, i2 = st.columns(2)
            with i1:
                fi_chart = (
                    alt.Chart(feat_imp.head(15))
                    .mark_bar(color=NAVY)
                    .encode(
                        y=alt.Y("feature:N", sort="-x", title="Engineered Feature"),
                        x=alt.X("importance:Q", title="Permutation MAE Importance (cycles)"),
                        tooltip=["feature:N", alt.Tooltip("importance:Q", format=".4f")],
                    )
                    .properties(title="Top 15 Engineered Features (Phase 3 Validation)", height=340)
                )
                st.altair_chart(fi_chart, use_container_width=True)
            with i2:
                si_chart = (
                    alt.Chart(sensor_imp.head(15))
                    .mark_bar(color=WATCH_AMBER)
                    .encode(
                        y=alt.Y("source_sensor:N", sort="-x", title="Source Channel"),
                        x=alt.X("importance_share_pct:Q", title="Importance Share (%)"),
                        tooltip=["source_sensor:N", "description:N", alt.Tooltip("importance_share_pct:Q", format=".2f")],
                    )
                    .properties(title="Aggregated Importance by Source Sensor / Cycle", height=340)
                )
                st.altair_chart(si_chart, use_container_width=True)
