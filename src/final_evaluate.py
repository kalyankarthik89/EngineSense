"""Official one-shot test-set evaluation, baseline comparison, and Phase 4 figures."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.config import get_project_root, load_config
from src.data_loader import load_rul_file, load_trajectory_file
from src.metrics import compute_regression_metrics
from src.predict import load_trusted_model, predict_last_cycle_rul


def compute_rul_band_metrics(
    preds_df: pd.DataFrame,
    bands: list[dict[str, Any]],
) -> pd.DataFrame:
    """Evaluate predictions across predefined actual-RUL ranges."""
    rows: list[dict[str, Any]] = []
    for band in bands:
        min_r = float(band["min_rul"])
        max_r = float(band["max_rul"]) if band["max_rul"] is not None else float("inf")
        mask = (preds_df["actual_rul"] >= min_r) & (preds_df["actual_rul"] <= max_r)
        sub = preds_df.loc[mask]
        if sub.empty:
            continue
        m = compute_regression_metrics(
            sub["actual_rul"].to_numpy(),
            sub["predicted_rul"].to_numpy(),
            clip_non_negative=False,
        )
        rows.append(
            {
                "rul_band": band["label"],
                "n_engines": int(len(sub)),
                "mae": m["mae"],
                "median_ae": m["median_ae"],
                "rmse": m["rmse"],
                "mean_signed_error": m["mean_signed_error"],
                "overestimation_rate": m["overestimation_rate"],
                "underestimation_rate": m["underestimation_rate"],
                "nasa_score_total": m["nasa_score_total"],
                "nasa_score_mean": m["nasa_score_mean"],
            }
        )
    return pd.DataFrame(rows)


def generate_phase4_figures(
    figures_dir: Path,
    preds_df: pd.DataFrame,
    baseline_df: pd.DataFrame,
    band_df: pd.DataFrame,
    model_name: str,
) -> list[Path]:
    """Generate sequential figures 19..25 for the official FD001 test evaluation."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams["figure.dpi"] = 120
    plt.rcParams["savefig.dpi"] = 200

    saved: list[Path] = []

    # 19: Official Test Actual vs. Predicted RUL
    fig, ax = plt.subplots(figsize=(7.5, 6.8))
    max_val = max(preds_df["actual_rul"].max(), preds_df["predicted_rul"].max()) + 10
    grid = np.linspace(0, max_val, 100)
    ax.plot(grid, grid, "k--", linewidth=1.2, label="Ideal Parity (y = x)")
    ax.fill_between(
        grid, np.maximum(0, grid - 15), grid + 15, color="gray", alpha=0.15, label="±15 Cycle Band"
    )
    sc = ax.scatter(
        preds_df["actual_rul"],
        preds_df["predicted_rul"],
        c=preds_df["signed_error"],
        cmap="coolwarm",
        vmin=-45,
        vmax=45,
        s=55,
        edgecolor="black",
        linewidth=0.5,
    )
    plt.colorbar(sc, ax=ax, label="Signed Error = Predicted - Actual (cycles)")
    ax.axhline(125, color="dimgray", linestyle=":", linewidth=1.1, label="Training Cap (125 cycles)")
    ax.set_title(f"Official FD001 Test Set (n=100): Actual vs. Predicted RUL\n({model_name})")
    ax.set_xlabel("Actual Official RUL (cycles)")
    ax.set_ylabel("Predicted RUL (cycles)")
    ax.set_xlim(0, max_val)
    ax.set_ylim(0, max_val)
    ax.legend(loc="upper left", fontsize=9)
    plt.tight_layout()
    p19 = figures_dir / "19_final_test_actual_vs_predicted_rul.png"
    fig.savefig(p19, bbox_inches="tight")
    plt.close(fig)
    saved.append(p19)

    # 20: Official Test Residual Distribution
    fig, ax = plt.subplots(figsize=(9, 4.8))
    sns.histplot(preds_df["signed_error"], bins=18, kde=True, color="#1f77b4", ax=ax)
    ax.axvline(0.0, color="black", linestyle="--", linewidth=1.2, label="Zero Error")
    mean_bias = preds_df["signed_error"].mean()
    ax.axvline(mean_bias, color="crimson", linestyle=":", linewidth=1.7, label=f"Mean Bias: {mean_bias:+.2f} cyc")
    ax.set_title(f"Official FD001 Test Set Residual Distribution (n=100, {model_name})")
    ax.set_xlabel("Signed Error = Predicted RUL - Actual RUL (cycles)")
    ax.set_ylabel("Test Engine Count")
    ax.legend()
    plt.tight_layout()
    p20 = figures_dir / "20_final_test_residual_distribution.png"
    fig.savefig(p20, bbox_inches="tight")
    plt.close(fig)
    saved.append(p20)

    # 21: Official Test Error by Engine (sorted by signed error, showing all 100 engines)
    ordered = preds_df.sort_values("signed_error").reset_index(drop=True)
    colors = ["#2ca02c" if d < 0 else "#d62728" for d in ordered["signed_error"]]
    fig, ax = plt.subplots(figsize=(14, 5.2))
    ax.bar(np.arange(len(ordered)), ordered["signed_error"], color=colors, width=0.8)
    ax.axhline(0.0, color="black", linewidth=0.9)
    ax.set_title(f"Official FD001 Test Signed Error Across All 100 Engines (Sorted, {model_name})")
    ax.set_xlabel("Test Engines Ranked from Most Early (Green) to Most Late (Red)")
    ax.set_ylabel("Signed Error (cycles)")
    plt.tight_layout()
    p21 = figures_dir / "21_final_test_error_by_engine.png"
    fig.savefig(p21, bbox_inches="tight")
    plt.close(fig)
    saved.append(p21)

    # 22: Official Test Baseline Comparison
    short_labels = [
        "Dummy Median\n(100-eng, raw RUL)",
        "Cycle-Only Linear\n(100-eng, raw RUL)",
        "Final HistGB\n(100-eng, cap=125)",
    ]
    plot_base = baseline_df.copy()
    plot_base["short_label"] = short_labels[: len(plot_base)]

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.0))
    sns.barplot(
        data=plot_base,
        x="short_label",
        y="mae",
        hue="short_label",
        palette=["#7f7f7f", "#ff7f0e", "#1f77b4"],
        legend=False,
        ax=axes[0],
    )
    for idx, row in enumerate(plot_base.itertuples()):
        axes[0].text(idx, row.mae + 0.6, f"{row.mae:.2f}", ha="center", fontsize=9.5, fontweight="bold")
    axes[0].set_ylim(0, plot_base["mae"].max() * 1.18)
    axes[0].set_title("Official FD001 Test MAE (n=100, Refitted on 100 Train Engines)")
    axes[0].set_xlabel("")
    axes[0].set_ylabel("MAE (cycles, lower is better)")

    sns.barplot(
        data=plot_base,
        x="short_label",
        y="nasa_score_mean",
        hue="short_label",
        palette=["#7f7f7f", "#ff7f0e", "#1f77b4"],
        legend=False,
        ax=axes[1],
    )
    for idx, row in enumerate(plot_base.itertuples()):
        axes[1].text(idx, row.nasa_score_mean + 3.0, f"{row.nasa_score_mean:.2f}", ha="center", fontsize=9.5, fontweight="bold")
    axes[1].set_ylim(0, plot_base["nasa_score_mean"].max() * 1.18)
    axes[1].set_title("Official FD001 Test Mean NASA Asymmetric Penalty (n=100)")
    axes[1].set_xlabel("")
    axes[1].set_ylabel("Mean NASA Score per Engine (lower is better)")
    plt.tight_layout()
    p22 = figures_dir / "22_final_test_baseline_comparison.png"
    fig.savefig(p22, bbox_inches="tight")
    plt.close(fig)
    saved.append(p22)

    # 23: Error by True-RUL Range
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8))
    sns.barplot(data=band_df, x="rul_band", y="mae", color="#1f77b4", ax=axes[0])
    for idx, row in enumerate(band_df.itertuples()):
        axes[0].text(idx, row.mae + 0.8, f"{row.mae:.1f}\n(n={row.n_engines})", ha="center", fontsize=8.5)
    axes[0].set_ylim(0, band_df["mae"].max() * 1.25)
    axes[0].set_title("Official FD001 Test MAE by True RUL Range")
    axes[0].set_xlabel("Actual Official RUL Range")
    axes[0].set_ylabel("MAE (cycles)")

    band_colors = ["#1f77b4" if v < 0 else "#d62728" for v in band_df["mean_signed_error"]]
    axes[1].bar(band_df["rul_band"], band_df["mean_signed_error"], color=band_colors)
    axes[1].axhline(0.0, color="black", linewidth=0.9)
    axes[1].set_title("Official FD001 Test Mean Signed Bias by True RUL Range")
    axes[1].set_xlabel("Actual Official RUL Range")
    axes[1].set_ylabel("Mean Signed Error (cycles)")
    plt.tight_layout()
    p23 = figures_dir / "23_final_test_error_by_rul_range.png"
    fig.savefig(p23, bbox_inches="tight")
    plt.close(fig)
    saved.append(p23)

    # 24: Predicted Health-Category Distribution (Demonstration Only)
    cat_order = ["Critical", "Watch", "Healthy"]
    cat_palette = {"Critical": "#d62728", "Watch": "#ff7f0e", "Healthy": "#2ca02c"}
    cat_counts = preds_df["predicted_health_category"].value_counts().reindex(cat_order, fill_value=0)
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    sns.barplot(
        x=cat_counts.index,
        y=cat_counts.values,
        hue=cat_counts.index,
        palette=cat_palette,
        legend=False,
        ax=axes[0],
    )
    for idx, val in enumerate(cat_counts.values):
        axes[0].text(idx, val + 1.0, f"{val} engines", ha="center", fontsize=9.5, fontweight="bold")
    axes[0].set_ylim(0, max(cat_counts.values) * 1.18)
    axes[0].set_title("Official Test Engines by Demonstration Health Category (n=100)")
    axes[0].set_xlabel("Predicted Risk Category (<=30 Critical, 31-60 Watch, >60 Healthy)")
    axes[0].set_ylabel("Engine Count")

    sns.boxplot(
        data=preds_df,
        x="predicted_health_category",
        y="actual_rul",
        hue="predicted_health_category",
        order=cat_order,
        hue_order=cat_order,
        palette=cat_palette,
        legend=False,
        ax=axes[1],
    )
    axes[1].set_title("Actual Official RUL Distribution Within Each Predicted Category")
    axes[1].set_xlabel("Demonstration Health Category")
    axes[1].set_ylabel("Actual Official RUL (cycles)")
    plt.tight_layout()
    p24 = figures_dir / "24_final_test_health_category_distribution.png"
    fig.savefig(p24, bbox_inches="tight")
    plt.close(fig)
    saved.append(p24)

    # 25: Early vs. Late Prediction Penalties
    timing_order = ["Early (d < 0)", "Late / On-Time (d >= 0)"]
    timing_palette = {"Early (d < 0)": "#2ca02c", "Late / On-Time (d >= 0)": "#d62728"}
    tp = preds_df.copy()
    tp["prediction_timing"] = np.where(tp["signed_error"] < 0, "Early (d < 0)", "Late / On-Time (d >= 0)")

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8))
    sns.boxplot(
        data=tp,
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
        data=tp, x="prediction_timing", y="abs_error", order=timing_order, color="black", size=4.5, alpha=0.7, ax=axes[0]
    )
    axes[0].set_title("Official Test Absolute Error: Early vs. Late Predictions")
    axes[0].set_xlabel("")
    axes[0].set_ylabel("Absolute Error (cycles)")

    axes[1].scatter(
        tp["signed_error"],
        tp["nasa_penalty"],
        c=np.where(tp["signed_error"] < 0, "#2ca02c", "#d62728"),
        s=45,
        alpha=0.85,
        edgecolor="black",
        linewidth=0.4,
    )
    axes[1].axvline(0.0, color="black", linestyle="--", linewidth=0.9)
    axes[1].set_title("Official Test NASA Asymmetric Penalty vs. Signed Error (n=100)")
    axes[1].set_xlabel("Signed Error = Predicted - Actual (cycles)")
    axes[1].set_ylabel("Asymmetric NASA Penalty")
    plt.tight_layout()
    p25 = figures_dir / "25_final_test_early_vs_late_penalties.png"
    fig.savefig(p25, bbox_inches="tight")
    plt.close(fig)
    saved.append(p25)

    return saved


def run_final_evaluation(root: Path | None = None) -> dict[str, Any]:
    """Run one-shot official FD001 test evaluation using frozen final artifacts."""
    project_root = root or get_project_root()
    pipe_cfg = load_config(project_root / "config" / "pipeline_config.yaml")
    model_cfg = load_config(project_root / "config" / "model_config.yaml")
    final_cfg = model_cfg["final_evaluation"]
    hc = model_cfg["health_categories"]

    raw_dir = project_root / pipe_cfg["paths"]["raw_dir"]
    test_df = load_trajectory_file(raw_dir / "test_FD001.txt", dataset_name="test_FD001", validate=True)
    rul_df = load_rul_file(raw_dir / "RUL_FD001.txt", test_df=test_df, rul_col="actual_rul", validate=True)

    final_pipe, final_meta = load_trusted_model(project_root / final_cfg["final_model_path"])
    dummy_pipe, _ = load_trusted_model(project_root / final_cfg["final_dummy_baseline_path"])
    cycle_pipe, _ = load_trusted_model(project_root / final_cfg["final_cycle_baseline_path"])

    crit_max = float(hc["critical_max_rul"])
    watch_max = float(hc["watch_max_rul"])
    model_version = str(final_meta.get("artifact_format_version", "1.0.0"))
    cap = int(pipe_cfg["targets"]["default_cap"])

    t_inf0 = time.perf_counter()
    pred_out = predict_last_cycle_rul(
        test_df,
        pipeline=final_pipe,
        model_version=model_version,
        critical_max_rul=crit_max,
        watch_max_rul=watch_max,
        clip_non_negative=True,
    )
    inference_sec = time.perf_counter() - t_inf0

    merged = pred_out.merge(rul_df, on="engine_id", how="inner", validate="one_to_one").sort_values("engine_id")
    if len(merged) != 100:
        raise AssertionError(f"Expected 100 aligned test predictions, got {len(merged)}.")

    merged["actual_rul_capped_ref"] = np.minimum(merged["actual_rul"], cap)
    merged["signed_error"] = merged["predicted_rul"] - merged["actual_rul"]
    merged["abs_error"] = np.abs(merged["signed_error"])
    merged["nasa_penalty"] = np.where(
        merged["signed_error"] < 0.0,
        np.expm1(np.clip(-merged["signed_error"] / 13.0, None, 700.0)),
        np.expm1(np.clip(merged["signed_error"] / 10.0, None, 700.0)),
    )

    official_metrics = compute_regression_metrics(
        merged["actual_rul"].to_numpy(dtype=np.float64),
        merged["predicted_rul"].to_numpy(dtype=np.float64),
        clip_non_negative=False,
    )
    capped_ref_metrics = compute_regression_metrics(
        merged["actual_rul_capped_ref"].to_numpy(dtype=np.float64),
        merged["predicted_rul"].to_numpy(dtype=np.float64),
        clip_non_negative=False,
    )

    # Evaluate frozen baselines on exact same 100 test endpoints
    baseline_rows: list[dict[str, Any]] = []
    for label, b_pipe in [
        ("Dummy Median (100-engine refit, raw RUL)", dummy_pipe),
        ("Cycle-Only Linear (100-engine refit, raw RUL)", cycle_pipe),
    ]:
        b_pred = predict_last_cycle_rul(
            test_df, pipeline=b_pipe, model_version=model_version, clip_non_negative=True
        ).merge(rul_df, on="engine_id", how="inner", validate="one_to_one")
        bm = compute_regression_metrics(
            b_pred["actual_rul"].to_numpy(dtype=np.float64),
            b_pred["predicted_rul"].to_numpy(dtype=np.float64),
            clip_non_negative=False,
        )
        rel_red = 100.0 * (bm["mae"] - official_metrics["mae"]) / bm["mae"]
        baseline_rows.append(
            {
                "model_name": label,
                **bm,
                "final_model_relative_mae_reduction_pct": rel_red,
            }
        )

    baseline_rows.append(
        {
            "model_name": f"{final_meta['selected_experiment_name']} (Final)",
            **official_metrics,
            "final_model_relative_mae_reduction_pct": 0.0,
        }
    )
    baseline_df = pd.DataFrame(baseline_rows)

    band_df = compute_rul_band_metrics(merged, bands=final_cfg["rul_bands"])

    # Reload verification on saved final_model.joblib
    reloaded_pipe, _ = load_trusted_model(project_root / final_cfg["final_model_path"])
    reloaded_pred = predict_last_cycle_rul(
        test_df,
        pipeline=reloaded_pipe,
        model_version=model_version,
        critical_max_rul=crit_max,
        watch_max_rul=watch_max,
        clip_non_negative=True,
    )
    if not np.allclose(merged["predicted_rul"], reloaded_pred["predicted_rul"], atol=1e-12):
        raise AssertionError("Reloaded final_model.joblib predictions do not match!")

    # Persist evaluation CSVs and JSON
    metrics_json_path = project_root / final_cfg["final_test_metrics_json"]
    preds_csv_path = project_root / final_cfg["final_test_predictions_csv"]
    baseline_csv_path = project_root / final_cfg["final_baseline_comparison_csv"]
    band_csv_path = project_root / final_cfg["final_rul_band_metrics_csv"]

    for p in (metrics_json_path, preds_csv_path, baseline_csv_path, band_csv_path):
        p.parent.mkdir(parents=True, exist_ok=True)

    merged.to_csv(preds_csv_path, index=False)
    baseline_df.to_csv(baseline_csv_path, index=False)
    band_df.to_csv(band_csv_path, index=False)

    health_dist = merged["predicted_health_category"].value_counts().to_dict()
    metrics_payload = {
        "evaluation_scope": "Official NASA C-MAPSS test_FD001.txt vs. RUL_FD001.txt (100 endpoints)",
        "model_name": final_meta["selected_experiment_name"],
        "artifact_version": model_version,
        "test_dataset": {
            "n_engines": int(test_df["engine_id"].nunique()),
            "n_rows": int(len(test_df)),
        },
        "inference_runtime_sec": inference_sec,
        "official_raw_rul_metrics": official_metrics,
        "secondary_capped_125_reference_metrics": capped_ref_metrics,
        "demonstration_health_category_counts": health_dist,
        "baseline_comparison": baseline_rows,
        "rul_band_breakdown": band_df.to_dict(orient="records"),
    }
    with metrics_json_path.open("w", encoding="utf-8") as fh:
        json.dump(metrics_payload, fh, indent=2)

    # Update final_model_metadata.json with measured inference runtime & official test metrics
    final_meta_path = project_root / final_cfg["final_model_metadata_path"]
    final_meta["official_test_evaluation"] = {
        "inference_runtime_sec": inference_sec,
        "official_raw_rul_metrics": official_metrics,
        "secondary_capped_125_reference_metrics": capped_ref_metrics,
    }
    with final_meta_path.open("w", encoding="utf-8") as fh:
        json.dump(final_meta, fh, indent=2)

    figures_dir = project_root / pipe_cfg["paths"]["figures_dir"]
    fig_paths = generate_phase4_figures(
        figures_dir=figures_dir,
        preds_df=merged,
        baseline_df=baseline_df,
        band_df=band_df,
        model_name=final_meta["selected_experiment_name"],
    )
    metrics_payload["figure_paths"] = [str(p.relative_to(project_root)) for p in fig_paths]
    return metrics_payload


def main() -> None:
    res = run_final_evaluation()
    m = res["official_raw_rul_metrics"]
    print("=== EngineSense Phase 4 Official Test Evaluation Summary ===")
    print(f"Evaluated {m['n_samples']} official FD001 test endpoints in {res['inference_runtime_sec']:.4f}s")
    print(
        f"Official Raw RUL -> MAE={m['mae']:.3f}, MedianAE={m['median_ae']:.3f}, "
        f"RMSE={m['rmse']:.3f}, R2={m['r2']:.3f}"
    )
    print(
        f"Signed Error={m['mean_signed_error']:+.3f}, "
        f"Overestimation={m['overestimation_rate']*100:.1f}%, "
        f"Underestimation={m['underestimation_rate']*100:.1f}%"
    )
    print(
        f"NASA PHM Score -> Total={m['nasa_score_total']:.3f}, Mean={m['nasa_score_mean']:.3f}"
    )
    print("Health categories (demo):", res["demonstration_health_category_counts"])
    print(f"Generated {len(res['figure_paths'])} figures.")


if __name__ == "__main__":
    main()
