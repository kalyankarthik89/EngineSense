"""Endpoint evaluation, interpretability, and visualization helpers for EngineSense."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.inspection import permutation_importance
from sklearn.pipeline import Pipeline

from src.metrics import (
    clip_non_negative_predictions,
    compute_nasa_phm_score,
    compute_regression_metrics,
)
from src.schema import SENSOR_COLUMNS, SENSOR_INFO_MAP
from src.validation_protocol import truncate_trajectories_at_cutoffs


def extract_endpoint_indices(
    metadata_df: pd.DataFrame,
    cutoffs_df: pd.DataFrame,
) -> tuple[np.ndarray, pd.DataFrame]:
    """Return positional row indices and aligned cutoff labels for one endpoint per engine."""
    if metadata_df.empty:
        raise ValueError("metadata_df cannot be empty.")

    work = metadata_df.reset_index(drop=True).copy()
    work["_pos"] = np.arange(len(work))
    last_rows = (
        work.sort_values(["engine_id", "cycle"])
        .groupby("engine_id", as_index=False)
        .tail(1)
        .sort_values("engine_id")
    )

    merged = last_rows.merge(
        cutoffs_df.sort_values("engine_id"),
        on="engine_id",
        how="inner",
        validate="one_to_one",
    )
    if len(merged) != len(cutoffs_df):
        raise ValueError(
            f"Endpoint alignment mismatch: expected {len(cutoffs_df)} engines, got {len(merged)}."
        )
    if not (merged["cycle"].to_numpy() == merged["cutoff_cycle"].to_numpy()).all():
        raise ValueError("Last observed cycle does not match expected cutoff_cycle.")

    return merged["_pos"].to_numpy(dtype=int), merged


def predict_at_endpoints(
    pipeline: Pipeline,
    truncated_df: pd.DataFrame,
    cutoffs_df: pd.DataFrame,
    clip_non_negative: bool = True,
) -> pd.DataFrame:
    """Predict RUL at the final observed cycle per engine using truncated histories only."""
    preprocessor = pipeline.named_steps["preprocessor"]
    regressor = pipeline.named_steps["regressor"]

    X_feat, meta_df = preprocessor.transform_with_metadata(truncated_df)
    raw_preds = np.asarray(regressor.predict(X_feat), dtype=np.float64)
    if clip_non_negative:
        raw_preds = clip_non_negative_predictions(raw_preds)

    pos_idx, aligned = extract_endpoint_indices(meta_df, cutoffs_df)
    ep_preds = raw_preds[pos_idx]
    ep_true = aligned["RUL_raw"].to_numpy(dtype=np.float64)

    signed_err = ep_preds - ep_true
    penalties = np.where(
        signed_err < 0.0,
        np.expm1(np.clip(-signed_err / 13.0, None, 700.0)),
        np.expm1(np.clip(signed_err / 10.0, None, 700.0)),
    )

    out = pd.DataFrame(
        {
            "engine_id": aligned["engine_id"].to_numpy(dtype=int),
            "cutoff_cycle": aligned["cutoff_cycle"].to_numpy(dtype=int),
            "total_cycles": aligned["total_cycles"].to_numpy(dtype=int),
            "RUL_raw": aligned["RUL_raw"].to_numpy(dtype=int),
            "RUL_capped": aligned["RUL_capped"].to_numpy(dtype=int),
            "predicted_RUL": ep_preds,
            "signed_error": signed_err,
            "abs_error": np.abs(signed_err),
            "nasa_penalty": penalties,
        }
    )
    return out.sort_values("engine_id").reset_index(drop=True)


def evaluate_multi_cutoff_checkpoints(
    pipeline: Pipeline,
    val_df: pd.DataFrame,
    multi_cutoffs_df: pd.DataFrame,
    clip_non_negative: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Evaluate predictions separately at each lifecycle fraction checkpoint."""
    stage_metrics: list[dict[str, Any]] = []
    stage_preds: list[pd.DataFrame] = []

    for frac, grp in multi_cutoffs_df.groupby("lifecycle_fraction", sort=True):
        truncated = truncate_trajectories_at_cutoffs(val_df, grp)
        preds_df = predict_at_endpoints(
            pipeline,
            truncated,
            grp,
            clip_non_negative=clip_non_negative,
        )
        preds_df["lifecycle_fraction"] = float(frac)
        stage_preds.append(preds_df)

        metrics = compute_regression_metrics(
            preds_df["RUL_raw"].to_numpy(),
            preds_df["predicted_RUL"].to_numpy(),
            clip_non_negative=False,
        )
        metrics["lifecycle_fraction"] = float(frac)
        stage_metrics.append(metrics)

    return pd.DataFrame(stage_metrics), pd.concat(stage_preds, ignore_index=True)


def map_feature_to_sensor(feature_name: str) -> str:
    """Map an engineered feature column back to its source sensor or 'cycle'."""
    if feature_name == "cycle":
        return "cycle"
    for sensor in sorted(SENSOR_COLUMNS, key=len, reverse=True):
        if feature_name == sensor or feature_name.startswith(f"{sensor}_"):
            return sensor
    return "other"


def aggregate_importance_by_sensor(feature_importance_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate feature-level importance scores by source sensor channel."""
    df = feature_importance_df.copy()
    df["source_sensor"] = df["feature"].map(map_feature_to_sensor)
    agg = (
        df.groupby("source_sensor", as_index=False)["importance"]
        .sum()
        .sort_values("importance", ascending=False)
        .reset_index(drop=True)
    )
    agg["description"] = agg["source_sensor"].map(
        lambda s: SENSOR_INFO_MAP[s].description if s in SENSOR_INFO_MAP else "Operating cycle index"
    )
    total = agg["importance"].sum()
    agg["importance_share_pct"] = (100.0 * agg["importance"] / total) if total > 0 else 0.0
    return agg


def compute_descriptive_feature_importance(
    pipeline: Pipeline,
    eval_df: pd.DataFrame,
    target_col: str = "RUL_raw",
    random_seed: int = 42,
    n_repeats: int = 10,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute descriptive permutation and native feature importance on transformed features."""
    preprocessor = pipeline.named_steps["preprocessor"]
    regressor = pipeline.named_steps["regressor"]

    X_eval = preprocessor.transform(eval_df)
    y_eval = eval_df[target_col].to_numpy(dtype=np.float64)
    feature_names = list(X_eval.columns)

    perm = permutation_importance(
        regressor,
        X_eval,
        y_eval,
        scoring="neg_mean_absolute_error",
        n_repeats=n_repeats,
        random_state=random_seed,
        n_jobs=1,
    )

    fi_df = pd.DataFrame(
        {
            "feature": feature_names,
            "importance": np.maximum(perm.importances_mean, 0.0),
            "perm_importance_mean": perm.importances_mean,
            "perm_importance_std": perm.importances_std,
        }
    )

    if hasattr(regressor, "feature_importances_"):
        fi_df["native_importance"] = np.asarray(regressor.feature_importances_, dtype=np.float64)
    elif hasattr(regressor, "coef_"):
        coef = np.asarray(regressor.coef_, dtype=np.float64).ravel()
        fi_df["native_coef"] = coef
        fi_df["native_importance"] = np.abs(coef)

    fi_df = fi_df.sort_values("importance", ascending=False).reset_index(drop=True)
    sensor_df = aggregate_importance_by_sensor(fi_df)
    return fi_df, sensor_df


def generate_phase3_figures(
    figures_dir: Path,
    model_comparison_df: pd.DataFrame,
    cv_fold_df: pd.DataFrame,
    ablation_df: pd.DataFrame,
    val_preds_df: pd.DataFrame,
    multi_stage_df: pd.DataFrame,
    feature_imp_df: pd.DataFrame,
    sensor_imp_df: pd.DataFrame,
    selected_pipeline: Pipeline,
    val_df: pd.DataFrame,
    selected_model_name: str,
) -> list[Path]:
    """Create all 10 Phase 3 diagnostic and model-selection figures under reports/figures/."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams["figure.dpi"] = 120
    plt.rcParams["savefig.dpi"] = 200

    saved_paths: list[Path] = []

    # 09: Cross-validation model comparison (Stage 1 on RUL_raw)
    stage1 = model_comparison_df[model_comparison_df["stage"] == "stage1_benchmark"].sort_values("oof_mae")
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    sns.barplot(data=stage1, y="experiment_name", x="oof_mae", hue="family", dodge=False, ax=axes[0])
    axes[0].set_title("5-Fold CV Out-of-Fold Endpoint MAE (Stage 1)")
    axes[0].set_xlabel("MAE (cycles, lower is better)")
    axes[0].set_ylabel("Model Configuration")
    axes[0].legend(title="Family", loc="lower right", fontsize=8.5, framealpha=0.92)
    sns.barplot(data=stage1, y="experiment_name", x="oof_rmse", hue="family", dodge=False, ax=axes[1])
    axes[1].set_title("5-Fold CV Out-of-Fold Endpoint RMSE (Stage 1)")
    axes[1].set_xlabel("RMSE (cycles, lower is better)")
    axes[1].set_ylabel("")
    if axes[1].get_legend() is not None:
        axes[1].get_legend().remove()
    plt.tight_layout()
    p09 = figures_dir / "09_cv_model_comparison.png"
    fig.savefig(p09, bbox_inches="tight")
    plt.close(fig)
    saved_paths.append(p09)

    # 10: Fold-level performance comparison (best candidate per family across 5 folds)
    best_per_family = (
        stage1.sort_values("oof_mae")
        .groupby("family", as_index=False)
        .first()["experiment_name"]
        .tolist()
    )
    fold_sub = cv_fold_df[
        (cv_fold_df["stage"] == "stage1_benchmark")
        & (cv_fold_df["experiment_name"].isin(best_per_family))
    ].copy()
    fig, ax = plt.subplots(figsize=(11, 5))
    sns.boxplot(data=fold_sub, x="experiment_name", y="mae", color="#aec7e8", width=0.45, ax=ax)
    sns.stripplot(data=fold_sub, x="experiment_name", y="mae", color="#1f77b4", size=7, ax=ax)
    ax.set_title("Fold-Level Endpoint MAE Across 5 GroupKFold Folds (Best per Family)")
    ax.set_xlabel("Model Configuration")
    ax.set_ylabel("Fold Endpoint MAE (cycles)")
    plt.xticks(rotation=15, ha="right")
    plt.tight_layout()
    p10 = figures_dir / "10_cv_fold_performance.png"
    fig.savefig(p10, bbox_inches="tight")
    plt.close(fig)
    saved_paths.append(p10)

    # 11: Feature, Target, and Near-Constant Sensor Ablation Comparison
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2))
    exp_a = ablation_df[ablation_df["ablation_group"] == "ExpA_FeatureEngineering"]
    sns.barplot(data=exp_a, x="family", y="oof_mae", hue="feature_mode", ax=axes[0])
    axes[0].set_title("Exp A: Feature Engineering Ablation")
    axes[0].set_xlabel("Model Family")
    axes[0].set_ylabel("CV OOF Endpoint MAE (cycles)")
    axes[0].set_ylim(0, exp_a["oof_mae"].max() * 1.28)
    axes[0].legend(title="Feature Mode", loc="upper right", fontsize=8, framealpha=0.92)
    axes[0].tick_params(axis="x", rotation=15)

    exp_b = ablation_df[ablation_df["ablation_group"] == "ExpB_TargetCap"]
    sns.barplot(data=exp_b, x="family", y="oof_mae", hue="target_mode", ax=axes[1])
    axes[1].set_title("Exp B: Raw vs. Capped (125) Target")
    axes[1].set_xlabel("Model Family")
    axes[1].set_ylabel("CV OOF MAE vs. Raw RUL (cycles)")
    axes[1].set_ylim(0, exp_b["oof_mae"].max() * 1.25)
    axes[1].legend(title="Training Target", loc="upper right", fontsize=8, framealpha=0.92)
    axes[1].tick_params(axis="x", rotation=15)

    exp_c = ablation_df[ablation_df["ablation_group"] == "ExpC_NearConstantSensor"]
    sns.barplot(data=exp_c, x="family", y="oof_mae", hue="sensor_config", ax=axes[2])
    axes[2].set_title("Exp C: Retain vs. Drop s6_P15")
    axes[2].set_xlabel("Model Family")
    axes[2].set_ylabel("CV OOF Endpoint MAE (cycles)")
    axes[2].set_ylim(0, exp_c["oof_mae"].max() * 1.28)
    axes[2].legend(title="Sensor Config", loc="upper right", fontsize=8, framealpha=0.92)
    axes[2].tick_params(axis="x", rotation=15)

    plt.tight_layout()
    p11 = figures_dir / "11_feature_ablation_comparison.png"
    fig.savefig(p11, bbox_inches="tight")
    plt.close(fig)
    saved_paths.append(p11)

    # 12: Held-out validation Actual vs. Predicted RUL scatter plot
    fig, ax = plt.subplots(figsize=(7, 6.5))
    max_val = max(val_preds_df["RUL_raw"].max(), val_preds_df["predicted_RUL"].max()) + 10
    grid = np.linspace(0, max_val, 100)
    ax.plot(grid, grid, "k--", linewidth=1.2, label="Ideal Parity (y = x)")
    ax.fill_between(grid, np.maximum(0, grid - 15), grid + 15, color="gray", alpha=0.15, label="±15 Cycle Band")
    sc = ax.scatter(
        val_preds_df["RUL_raw"],
        val_preds_df["predicted_RUL"],
        c=val_preds_df["signed_error"],
        cmap="coolwarm",
        vmin=-40,
        vmax=40,
        s=75,
        edgecolor="black",
        linewidth=0.7,
    )
    plt.colorbar(sc, ax=ax, label="Signed Error (Predicted - Actual cycles)")
    for row in val_preds_df.itertuples():
        ax.annotate(f"E{row.engine_id}", (row.RUL_raw + 1.2, row.predicted_RUL + 1.2), fontsize=7.5)
    ax.set_title(f"Held-Out Validation Endpoints (n=20): Actual vs. Predicted RUL\n({selected_model_name})")
    ax.set_xlabel("Actual Remaining Useful Life (cycles)")
    ax.set_ylabel("Predicted Remaining Useful Life (cycles)")
    ax.set_xlim(0, max_val)
    ax.set_ylim(0, max_val)
    ax.legend(loc="upper left")
    plt.tight_layout()
    p12 = figures_dir / "12_heldout_actual_vs_predicted_rul.png"
    fig.savefig(p12, bbox_inches="tight")
    plt.close(fig)
    saved_paths.append(p12)

    # 13: Held-out residual distribution
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    sns.histplot(val_preds_df["signed_error"], bins=10, kde=True, color="#1f77b4", ax=ax)
    ax.axvline(0.0, color="black", linestyle="--", linewidth=1.2, label="Zero Error")
    mean_err = val_preds_df["signed_error"].mean()
    ax.axvline(mean_err, color="crimson", linestyle=":", linewidth=1.6, label=f"Mean Bias: {mean_err:+.2f} cyc")
    ax.set_title(f"Held-Out Validation Residual Distribution (n=20, {selected_model_name})")
    ax.set_xlabel("Signed Error = Predicted RUL - Actual RUL (cycles)")
    ax.set_ylabel("Engine Count")
    ax.legend()
    plt.tight_layout()
    p13 = figures_dir / "13_heldout_residual_distribution.png"
    fig.savefig(p13, bbox_inches="tight")
    plt.close(fig)
    saved_paths.append(p13)

    # 14: Held-out prediction errors by engine
    err_sorted = val_preds_df.sort_values("signed_error").reset_index(drop=True)
    colors = ["#2ca02c" if d < 0 else "#d62728" for d in err_sorted["signed_error"]]
    fig, ax = plt.subplots(figsize=(10, 5.5))
    ax.barh(
        [f"Engine {eid} (RUL={rul})" for eid, rul in zip(err_sorted["engine_id"], err_sorted["RUL_raw"])],
        err_sorted["signed_error"],
        color=colors,
    )
    ax.axvline(0, color="black", linewidth=0.9)
    ax.set_title(f"Held-Out Signed Prediction Error by Engine ({selected_model_name})")
    ax.set_xlabel("Signed Error = Predicted - Actual (cycles)  [Green = Early, Red = Late]")
    ax.set_ylabel("Held-Out Engine")
    plt.tight_layout()
    p14 = figures_dir / "14_heldout_errors_by_engine.png"
    fig.savefig(p14, bbox_inches="tight")
    plt.close(fig)
    saved_paths.append(p14)

    # 15: Early vs. Late prediction error & NASA PHM penalty analysis
    vp = val_preds_df.copy()
    vp["prediction_timing"] = np.where(vp["signed_error"] < 0, "Early (d < 0)", "Late / On-Time (d >= 0)")
    timing_order = ["Early (d < 0)", "Late / On-Time (d >= 0)"]
    timing_palette = {"Early (d < 0)": "#2ca02c", "Late / On-Time (d >= 0)": "#d62728"}
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    sns.boxplot(
        data=vp,
        x="prediction_timing",
        y="abs_error",
        hue="prediction_timing",
        order=timing_order,
        hue_order=timing_order,
        palette=timing_palette,
        legend=False,
        ax=axes[0],
    )
    sns.stripplot(
        data=vp,
        x="prediction_timing",
        y="abs_error",
        order=timing_order,
        color="black",
        size=6,
        ax=axes[0],
    )
    axes[0].set_title("Held-Out Absolute Error: Early vs. Late Predictions")
    axes[0].set_xlabel("")
    axes[0].set_ylabel("Absolute Error (cycles)")

    axes[1].scatter(vp["signed_error"], vp["nasa_penalty"], c=np.where(vp["signed_error"] < 0, "#2ca02c", "#d62728"), s=70)
    axes[1].axvline(0, color="black", linestyle="--", linewidth=0.9)
    axes[1].set_title("NASA Asymmetric PHM Penalty vs. Signed Error (Held-Out)")
    axes[1].set_xlabel("Signed Error (cycles)")
    axes[1].set_ylabel("Asymmetric NASA Penalty")
    plt.tight_layout()
    p15 = figures_dir / "15_early_vs_late_prediction_analysis.png"
    fig.savefig(p15, bbox_inches="tight")
    plt.close(fig)
    saved_paths.append(p15)

    # 16: Feature & Aggregated Sensor Importance (descriptive)
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.8))
    top_feats = feature_imp_df.head(15)
    sns.barplot(data=top_feats, y="feature", x="importance", color="#1f77b4", ax=axes[0])
    axes[0].set_title("Top 15 Engineered Features (Permutation MAE Importance)")
    axes[0].set_xlabel("Mean MAE Increase When Permuted (cycles)")
    axes[0].set_ylabel("Engineered Feature")

    top_sensors = sensor_imp_df.head(15)
    sns.barplot(data=top_sensors, y="source_sensor", x="importance_share_pct", color="#ff7f0e", ax=axes[1])
    axes[1].set_title("Aggregated Importance Share by Source Sensor / Cycle")
    axes[1].set_xlabel("Share of Total Permutation Importance (%)")
    axes[1].set_ylabel("Source Channel")
    plt.tight_layout()
    p16 = figures_dir / "16_feature_and_sensor_importance.png"
    fig.savefig(p16, bbox_inches="tight")
    plt.close(fig)
    saved_paths.append(p16)

    # 17: Lifecycle-stage prediction errors (secondary multi-cutoff checkpoints)
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.5))
    axes[0].plot(multi_stage_df["lifecycle_fraction"] * 100, multi_stage_df["mae"], marker="o", linewidth=2, label="MAE")
    axes[0].plot(multi_stage_df["lifecycle_fraction"] * 100, multi_stage_df["rmse"], marker="s", linewidth=2, label="RMSE")
    axes[0].set_title("Held-Out Error Across Engine Lifecycle Stages (n=20 each)")
    axes[0].set_xlabel("Observed Lifecycle Fraction (%)")
    axes[0].set_ylabel("Error (cycles)")
    axes[0].legend()

    axes[1].bar(
        [f"{int(f * 100)}%" for f in multi_stage_df["lifecycle_fraction"]],
        multi_stage_df["mean_signed_error"],
        color=["#1f77b4" if v < 0 else "#d62728" for v in multi_stage_df["mean_signed_error"]],
    )
    axes[1].axhline(0, color="black", linewidth=0.9)
    axes[1].set_title("Mean Signed Bias Across Lifecycle Stages")
    axes[1].set_xlabel("Observed Lifecycle Fraction")
    axes[1].set_ylabel("Mean Signed Error (cycles)")
    plt.tight_layout()
    p17 = figures_dir / "17_lifecycle_stage_prediction_errors.png"
    fig.savefig(p17, bbox_inches="tight")
    plt.close(fig)
    saved_paths.append(p17)

    # 18: Representative held-out engine RUL prediction trajectories
    eng_lengths = val_df.groupby("engine_id")["cycle"].max().sort_values()
    rep_ids = [
        int(eng_lengths.index[0]),
        int(eng_lengths.index[len(eng_lengths) // 3]),
        int(eng_lengths.index[(2 * len(eng_lengths)) // 3]),
        int(eng_lengths.index[-1]),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(14, 8.5))
    for ax, eid in zip(axes.ravel(), rep_ids):
        sub = val_df[val_df["engine_id"] == eid].sort_values("cycle").copy()
        preds = clip_non_negative_predictions(selected_pipeline.predict(sub))
        cutoff_row = val_preds_df.loc[val_preds_df["engine_id"] == eid].iloc[0]

        ax.plot(sub["cycle"], sub["RUL_raw"], "k--", linewidth=1.6, label="Actual RUL_raw")
        ax.plot(sub["cycle"], sub["RUL_capped"], color="gray", linestyle=":", linewidth=1.5, label="RUL_capped (125)")
        ax.plot(sub["cycle"], preds, color="#1f77b4", linewidth=2.0, label="Causal Predicted RUL")
        ax.axvline(cutoff_row["cutoff_cycle"], color="crimson", linestyle="-.", linewidth=1.2, label=f"Primary Cutoff ({int(cutoff_row['cutoff_cycle'])})")
        ax.set_title(f"Held-Out Engine {eid} (Total Life: {int(sub['cycle'].max())} cycles)")
        ax.set_xlabel("Operating Cycle")
        ax.set_ylabel("RUL (cycles)")
        ax.legend(fontsize=8, loc="upper right")

    fig.suptitle(f"Causal RUL Prediction Trajectories on Representative Held-Out Engines ({selected_model_name})", y=1.01)
    plt.tight_layout()
    p18 = figures_dir / "18_representative_heldout_trajectories.png"
    fig.savefig(p18, bbox_inches="tight")
    plt.close(fig)
    saved_paths.append(p18)

    return saved_paths
