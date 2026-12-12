"""End-to-end Phase 3 model training, grouped CV, ablations, selection, and artifact saving."""

from __future__ import annotations

import hashlib
import json
import platform
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import sklearn

from src.config import get_project_root, load_config
from src.data_loader import load_trajectory_file
from src.evaluate import (
    compute_descriptive_feature_importance,
    evaluate_multi_cutoff_checkpoints,
    generate_phase3_figures,
    predict_at_endpoints,
)
from src.features import FeatureConfig
from src.metrics import clip_non_negative_predictions, compute_regression_metrics
from src.models import ModelSpec, build_estimator, build_full_sklearn_pipeline, load_model_candidates
from src.preprocessing import CausalPreprocessingPipeline
from src.splitting import iter_saved_cv_folds, load_split_metadata, verify_disjoint_engine_groups
from src.targets import add_rul_targets
from src.validation_protocol import (
    generate_multi_cutoff_schedule,
    generate_primary_validation_cutoffs,
    truncate_trajectories_at_cutoffs,
)


@dataclass(frozen=True)
class FoldCacheEntry:
    """Fold-isolated transformed datasets and aligned targets/endpoints."""

    fold_idx: int
    fit_engines: list[int]
    val_engines: list[int]
    X_fit: pd.DataFrame
    y_fit_raw: np.ndarray
    y_fit_capped: np.ndarray
    X_val_ep: pd.DataFrame
    y_val_ep_raw: np.ndarray
    y_val_ep_capped: np.ndarray
    val_ep_engine_ids: np.ndarray
    n_features: int


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _build_feature_config(pipeline_cfg: dict[str, Any]) -> FeatureConfig:
    feat_sec = pipeline_cfg["features"]
    return FeatureConfig(
        rolling_windows=tuple(feat_sec["rolling_windows"]),
        rolling_stats=tuple(feat_sec["rolling_stats"]),
        lags=tuple(feat_sec["lags"]),
        diffs=tuple(feat_sec["diffs"]),
        include_slope=bool(feat_sec["include_slope"]),
        slope_window=int(feat_sec["slope_window"]),
        include_cycle=bool(pipeline_cfg["sensor_selection"]["include_cycle"]),
        early_cycle_strategy=str(feat_sec["early_cycle_strategy"]),
    )


def _prepare_fold_cache(
    folds: list[tuple[int, pd.DataFrame, pd.DataFrame, list[int], list[int]]],
    fold_cutoffs: dict[int, pd.DataFrame],
    fold_truncated_val: dict[int, pd.DataFrame],
    feature_mode: str,
    near_constant_nunique_tol: int | None,
    requires_scaling: bool,
    constant_std_tol: float,
    feature_config: FeatureConfig,
    raw_col: str,
    capped_col: str,
) -> list[FoldCacheEntry]:
    """Fit CausalPreprocessingPipeline independently inside every fold (zero leakage)."""
    entries: list[FoldCacheEntry] = []
    for fold_idx, fit_df, _, fit_ids, val_ids in folds:
        pre = CausalPreprocessingPipeline(
            constant_std_tol=constant_std_tol,
            near_constant_nunique_tol=near_constant_nunique_tol,
            feature_config=feature_config,
            feature_mode=feature_mode,
            scale_features=requires_scaling,
        ).fit(fit_df, fit_df[raw_col])

        X_fit = pre.transform(fit_df)
        y_fit_raw = fit_df[raw_col].to_numpy(dtype=np.float64)
        y_fit_capped = fit_df[capped_col].to_numpy(dtype=np.float64)

        trunc_df = fold_truncated_val[fold_idx]
        cutoffs_df = fold_cutoffs[fold_idx].sort_values("engine_id").reset_index(drop=True)
        X_val_all, meta_val = pre.transform_with_metadata(trunc_df)

        meta_work = meta_val.reset_index(drop=True).copy()
        meta_work["_pos"] = np.arange(len(meta_work))
        last_rows = (
            meta_work.sort_values(["engine_id", "cycle"])
            .groupby("engine_id", as_index=False)
            .tail(1)
            .sort_values("engine_id")
        )
        merged = last_rows.merge(cutoffs_df, on="engine_id", how="inner", validate="one_to_one")
        if len(merged) != len(cutoffs_df):
            raise AssertionError(f"Fold {fold_idx} endpoint count mismatch.")
        if not (merged["cycle"].to_numpy() == merged["cutoff_cycle"].to_numpy()).all():
            raise AssertionError(f"Fold {fold_idx} endpoint cycle mismatch.")

        ep_idx = merged["_pos"].to_numpy(dtype=int)
        X_val_ep = X_val_all.iloc[ep_idx].copy().reset_index(drop=True)

        entries.append(
            FoldCacheEntry(
                fold_idx=fold_idx,
                fit_engines=fit_ids,
                val_engines=val_ids,
                X_fit=X_fit,
                y_fit_raw=y_fit_raw,
                y_fit_capped=y_fit_capped,
                X_val_ep=X_val_ep,
                y_val_ep_raw=merged["RUL_raw"].to_numpy(dtype=np.float64),
                y_val_ep_capped=merged["RUL_capped"].to_numpy(dtype=np.float64),
                val_ep_engine_ids=merged["engine_id"].to_numpy(dtype=int),
                n_features=X_fit.shape[1],
            )
        )
    return entries


def _evaluate_cv_experiment(
    experiment_name: str,
    stage: str,
    spec: ModelSpec,
    fold_entries: list[FoldCacheEntry],
    target_mode: str,
    sensor_config_label: str,
    clip_non_negative: bool = True,
    ablation_group: str = "",
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Run 5-fold CV for a single configuration and aggregate fold + OOF metrics."""
    fold_rows: list[dict[str, Any]] = []
    oof_y_true_raw: list[np.ndarray] = []
    oof_y_true_capped: list[np.ndarray] = []
    oof_y_pred: list[np.ndarray] = []

    total_train_sec = 0.0
    total_pred_sec = 0.0

    for entry in fold_entries:
        y_fit = entry.y_fit_raw if target_mode == "RUL_raw" else entry.y_fit_capped
        estimator = build_estimator(spec.family, spec.params)

        t0 = time.perf_counter()
        estimator.fit(entry.X_fit, y_fit)
        train_sec = time.perf_counter() - t0

        t1 = time.perf_counter()
        raw_pred = np.asarray(estimator.predict(entry.X_val_ep), dtype=np.float64)
        pred_sec = time.perf_counter() - t1

        total_train_sec += train_sec
        total_pred_sec += pred_sec

        preds = clip_non_negative_predictions(raw_pred) if clip_non_negative else raw_pred
        fold_metrics = compute_regression_metrics(
            entry.y_val_ep_raw, preds, clip_non_negative=False
        )
        fold_rows.append(
            {
                "stage": stage,
                "ablation_group": ablation_group,
                "experiment_name": experiment_name,
                "family": spec.family,
                "target_mode": target_mode,
                "feature_mode": spec.feature_mode,
                "sensor_config": sensor_config_label,
                "n_features": entry.n_features,
                "fold": entry.fold_idx,
                "n_fit_engines": len(entry.fit_engines),
                "n_val_engines": len(entry.val_engines),
                "train_time_sec": train_sec,
                "pred_time_sec": pred_sec,
                **fold_metrics,
            }
        )
        oof_y_true_raw.append(entry.y_val_ep_raw)
        oof_y_true_capped.append(entry.y_val_ep_capped)
        oof_y_pred.append(preds)

    all_y_raw = np.concatenate(oof_y_true_raw)
    all_y_capped = np.concatenate(oof_y_true_capped)
    all_pred = np.concatenate(oof_y_pred)

    oof_metrics = compute_regression_metrics(all_y_raw, all_pred, clip_non_negative=False)
    capped_eval = compute_regression_metrics(all_y_capped, all_pred, clip_non_negative=False)

    fold_df = pd.DataFrame(fold_rows)
    summary: dict[str, Any] = {
        "stage": stage,
        "ablation_group": ablation_group,
        "experiment_name": experiment_name,
        "family": spec.family,
        "params_json": json.dumps(spec.params, sort_keys=True),
        "requires_scaling": spec.requires_scaling,
        "target_mode": target_mode,
        "feature_mode": spec.feature_mode,
        "sensor_config": sensor_config_label,
        "n_features": fold_entries[0].n_features,
        "n_oof_endpoints": int(len(all_y_raw)),
        "oof_mae": oof_metrics["mae"],
        "oof_rmse": oof_metrics["rmse"],
        "oof_r2": oof_metrics["r2"],
        "oof_mean_signed_error": oof_metrics["mean_signed_error"],
        "oof_overestimation_rate": oof_metrics["overestimation_rate"],
        "oof_underestimation_rate": oof_metrics["underestimation_rate"],
        "oof_nasa_total": oof_metrics["nasa_score_total"],
        "oof_nasa_mean": oof_metrics["nasa_score_mean"],
        "fold_mae_mean": float(fold_df["mae"].mean()),
        "fold_mae_std": float(fold_df["mae"].std(ddof=1)),
        "fold_rmse_mean": float(fold_df["rmse"].mean()),
        "fold_rmse_std": float(fold_df["rmse"].std(ddof=1)),
        "oof_mae_vs_capped_ref": capped_eval["mae"] if target_mode == "RUL_capped" else np.nan,
        "oof_rmse_vs_capped_ref": capped_eval["rmse"] if target_mode == "RUL_capped" else np.nan,
        "cv_train_time_sec": total_train_sec,
        "cv_pred_time_sec": total_pred_sec,
    }
    return summary, fold_rows


def main() -> None:
    overall_start = time.perf_counter()
    root = get_project_root()
    pipe_cfg = load_config(root / "config" / "pipeline_config.yaml")
    model_cfg = load_config(root / "config" / "model_config.yaml")

    raw_train_path = root / pipe_cfg["paths"]["raw_dir"] / "train_FD001.txt"
    split_meta_path = root / model_cfg["cv_protocol"]["reuse_split_metadata"]
    split_meta = load_split_metadata(split_meta_path)

    # Load ONLY train_FD001.txt; official test_FD001.txt and RUL_FD001.txt remain untouched
    train_full_raw = load_trajectory_file(
        raw_train_path, dataset_name="train_FD001", validate=True
    )
    cap = int(pipe_cfg["targets"]["default_cap"])
    raw_col = str(pipe_cfg["targets"]["raw_col"])
    capped_col = str(pipe_cfg["targets"]["capped_col"])
    train_full = add_rul_targets(
        train_full_raw, cap=cap, raw_col=raw_col, capped_col=capped_col
    )

    train_ids = [int(x) for x in split_meta["train_engine_ids"]]
    val_ids = [int(x) for x in split_meta["val_engine_ids"]]
    fit_80_df = train_full[train_full["engine_id"].isin(train_ids)].copy().reset_index(drop=True)
    holdout_20_df = train_full[train_full["engine_id"].isin(val_ids)].copy().reset_index(drop=True)
    verify_disjoint_engine_groups(fit_80_df, holdout_20_df, "fit_80", "holdout_20")

    folds = list(iter_saved_cv_folds(fit_80_df, split_meta_path))
    cv_proto = model_cfg["cv_protocol"]

    # Deterministic primary endpoints per CV fold validation engine (identical across all models)
    fold_cutoffs: dict[int, pd.DataFrame] = {}
    fold_truncated_val: dict[int, pd.DataFrame] = {}
    for fold_idx, _, fold_val_df, _, _ in folds:
        cutoffs = generate_primary_validation_cutoffs(
            fold_val_df,
            seed=int(cv_proto["fold_cutoff_seed_base"]) + fold_idx,
            min_cutoff_cycle=int(cv_proto["min_cutoff_cycle"]),
            min_remaining_cycles=int(cv_proto["min_remaining_cycles"]),
            low_frac=float(cv_proto["cutoff_frac_low"]),
            high_frac=float(cv_proto["cutoff_frac_high"]),
            cap=cap,
        )
        fold_cutoffs[fold_idx] = cutoffs
        fold_truncated_val[fold_idx] = truncate_trajectories_at_cutoffs(fold_val_df, cutoffs)

    feature_config = _build_feature_config(pipe_cfg)
    const_tol = float(pipe_cfg["sensor_selection"]["constant_std_tol"])
    clip_preds = bool(model_cfg["experiment"]["non_negative_predictions"])

    cache: dict[tuple[str, int | None, bool], list[FoldCacheEntry]] = {}

    def get_fold_entries(
        feature_mode: str, near_tol: int | None, requires_scaling: bool
    ) -> list[FoldCacheEntry]:
        key = (feature_mode, near_tol, requires_scaling)
        if key not in cache:
            cache[key] = _prepare_fold_cache(
                folds=folds,
                fold_cutoffs=fold_cutoffs,
                fold_truncated_val=fold_truncated_val,
                feature_mode=feature_mode,
                near_constant_nunique_tol=near_tol,
                requires_scaling=requires_scaling,
                constant_std_tol=const_tol,
                feature_config=feature_config,
                raw_col=raw_col,
                capped_col=capped_col,
            )
        return cache[key]

    candidates = load_model_candidates(model_cfg)
    all_summaries: list[dict[str, Any]] = []
    all_fold_rows: list[dict[str, Any]] = []
    spec_registry: dict[str, tuple[ModelSpec, str, int | None]] = {}

    # === STAGE 1: Core Model Family & Hyperparameter Benchmark (RUL_raw) ===
    print("[Stage 1] Running 5-fold CV benchmark across candidate models...", flush=True)
    for spec in candidates:
        entries = get_fold_entries(spec.feature_mode, None, spec.requires_scaling)
        summary, frows = _evaluate_cv_experiment(
            experiment_name=spec.name,
            stage="stage1_benchmark",
            spec=spec,
            fold_entries=entries,
            target_mode=raw_col,
            sensor_config_label="retain_s6_P15",
            clip_non_negative=clip_preds,
        )
        all_summaries.append(summary)
        all_fold_rows.extend(frows)
        spec_registry[spec.name] = (spec, raw_col, None)
        print(
            f"  {spec.name}: OOF MAE={summary['oof_mae']:.3f}, RMSE={summary['oof_rmse']:.3f} "
            f"({summary['cv_train_time_sec']:.2f}s)",
            flush=True,
        )

    stage1_df = pd.DataFrame(all_summaries)
    best_family_specs: dict[str, ModelSpec] = {}
    for fam in ("ridge", "random_forest", "hist_gradient_boosting"):
        best_name = (
            stage1_df[stage1_df["family"] == fam]
            .sort_values(["oof_mae", "oof_rmse", "oof_nasa_mean", "fold_mae_std"])
            .iloc[0]["experiment_name"]
        )
        best_family_specs[fam] = spec_registry[best_name][0]

    # === STAGE 2: Structured Ablations ===
    print("[Stage 2] Running structured ablations (Exp A, Exp B, Exp C)...", flush=True)
    ablation_summaries: list[dict[str, Any]] = []

    # Experiment A — Feature Engineering (cycle_only vs current_sensors vs full_causal)
    cycle_row = stage1_df[stage1_df["family"] == "cycle_only"].iloc[0].to_dict()
    cycle_row["ablation_group"] = "ExpA_FeatureEngineering"
    ablation_summaries.append(cycle_row)

    for fam, base_spec in best_family_specs.items():
        # Reference full_causal row from Stage 1
        ref_row = stage1_df[stage1_df["experiment_name"] == base_spec.name].iloc[0].to_dict()
        ref_row["ablation_group"] = "ExpA_FeatureEngineering"
        ablation_summaries.append(ref_row)

        # Current sensors + cycle
        curr_spec = ModelSpec(
            name=f"{base_spec.name}__current_sensors",
            family=base_spec.family,
            requires_scaling=base_spec.requires_scaling,
            feature_mode="current_sensors",
            params=base_spec.params,
        )
        entries_curr = get_fold_entries("current_sensors", None, curr_spec.requires_scaling)
        sum_curr, f_curr = _evaluate_cv_experiment(
            experiment_name=curr_spec.name,
            stage="stage2_ablation",
            spec=curr_spec,
            fold_entries=entries_curr,
            target_mode=raw_col,
            sensor_config_label="retain_s6_P15",
            clip_non_negative=clip_preds,
            ablation_group="ExpA_FeatureEngineering",
        )
        all_summaries.append(sum_curr)
        ablation_summaries.append(sum_curr)
        all_fold_rows.extend(f_curr)
        spec_registry[curr_spec.name] = (curr_spec, raw_col, None)

        # Cycle-only for each family
        cyc_spec = ModelSpec(
            name=f"{fam}__cycle_only",
            family=base_spec.family,
            requires_scaling=base_spec.requires_scaling,
            feature_mode="cycle_only",
            params=base_spec.params,
        )
        entries_cyc = get_fold_entries("cycle_only", None, cyc_spec.requires_scaling)
        sum_cyc, f_cyc = _evaluate_cv_experiment(
            experiment_name=cyc_spec.name,
            stage="stage2_ablation",
            spec=cyc_spec,
            fold_entries=entries_cyc,
            target_mode=raw_col,
            sensor_config_label="none_cycle_only",
            clip_non_negative=clip_preds,
            ablation_group="ExpA_FeatureEngineering",
        )
        all_summaries.append(sum_cyc)
        ablation_summaries.append(sum_cyc)
        all_fold_rows.extend(f_cyc)
        spec_registry[cyc_spec.name] = (cyc_spec, raw_col, None)

    # Experiment B — Raw vs. Capped RUL (125 cycles) evaluated on identical RUL_raw endpoints
    for fam, base_spec in best_family_specs.items():
        ref_row = stage1_df[stage1_df["experiment_name"] == base_spec.name].iloc[0].to_dict()
        ref_row["ablation_group"] = "ExpB_TargetCap"
        ablation_summaries.append(ref_row)

        entries_full = get_fold_entries("full_causal", None, base_spec.requires_scaling)
        cap_name = f"{base_spec.name}__capped125"
        sum_cap, f_cap = _evaluate_cv_experiment(
            experiment_name=cap_name,
            stage="stage2_ablation",
            spec=base_spec,
            fold_entries=entries_full,
            target_mode=capped_col,
            sensor_config_label="retain_s6_P15",
            clip_non_negative=clip_preds,
            ablation_group="ExpB_TargetCap",
        )
        all_summaries.append(sum_cap)
        ablation_summaries.append(sum_cap)
        all_fold_rows.extend(f_cap)
        spec_registry[cap_name] = (base_spec, capped_col, None)

    # Determine whether RUL_raw or RUL_capped performs better overall across ExpB before ExpC
    exp_b_df = pd.DataFrame([r for r in ablation_summaries if r["ablation_group"] == "ExpB_TargetCap"])
    best_exp_b_row = exp_b_df.sort_values(
        ["oof_mae", "oof_rmse", "oof_nasa_mean", "fold_mae_std"]
    ).iloc[0]
    exp_c_target_mode = str(best_exp_b_row["target_mode"])

    # Experiment C — Retaining vs. Dropping near-constant sensor s6_P15
    for fam, base_spec in best_family_specs.items():
        retain_name = (
            base_spec.name if exp_c_target_mode == raw_col else f"{base_spec.name}__capped125"
        )
        retain_row = next(r for r in all_summaries if r["experiment_name"] == retain_name).copy()
        retain_row["ablation_group"] = "ExpC_NearConstantSensor"
        ablation_summaries.append(retain_row)

        drop_name = f"{retain_name}__drop_s6_P15"
        entries_drop = get_fold_entries("full_causal", 2, base_spec.requires_scaling)
        sum_drop, f_drop = _evaluate_cv_experiment(
            experiment_name=drop_name,
            stage="stage2_ablation",
            spec=base_spec,
            fold_entries=entries_drop,
            target_mode=exp_c_target_mode,
            sensor_config_label="drop_s6_P15",
            clip_non_negative=clip_preds,
            ablation_group="ExpC_NearConstantSensor",
        )
        all_summaries.append(sum_drop)
        ablation_summaries.append(sum_drop)
        all_fold_rows.extend(f_drop)
        spec_registry[drop_name] = (base_spec, exp_c_target_mode, 2)

    # === MODEL SELECTION (Frozen strictly from CV results) ===
    comparison_df = pd.DataFrame(all_summaries)
    ranked_df = comparison_df.sort_values(
        ["oof_mae", "oof_rmse", "oof_nasa_mean", "fold_mae_std"],
        ascending=[True, True, True, True],
    ).reset_index(drop=True)

    winner_row = ranked_df.iloc[0]
    winner_name = str(winner_row["experiment_name"])
    winner_spec, winner_target_mode, winner_near_tol = spec_registry[winner_name]

    # === REFIT FROZEN SELECTION ON ALL 80 FITTING ENGINES ===
    print(f"[Freeze] Selected CV winner: {winner_name}. Refitting on 80 engines...", flush=True)
    selected_pipeline = build_full_sklearn_pipeline(
        spec=winner_spec,
        constant_std_tol=const_tol,
        near_constant_nunique_tol=winner_near_tol,
        feature_config=feature_config,
    )
    t_refit = time.perf_counter()
    selected_pipeline.fit(fit_80_df, fit_80_df[winner_target_mode].to_numpy(dtype=np.float64))
    refit_time_sec = time.perf_counter() - t_refit

    # === HELD-OUT VALIDATION (Single evaluation on frozen 20-engine partition) ===
    val_proto = pipe_cfg["validation_protocol"]
    holdout_cutoffs = generate_primary_validation_cutoffs(
        holdout_20_df,
        seed=int(val_proto["primary_cutoff_seed"]),
        min_cutoff_cycle=int(val_proto["min_cutoff_cycle"]),
        min_remaining_cycles=int(val_proto["min_remaining_cycles"]),
        low_frac=float(val_proto["cutoff_frac_low"]),
        high_frac=float(val_proto["cutoff_frac_high"]),
        cap=cap,
    )
    holdout_truncated = truncate_trajectories_at_cutoffs(holdout_20_df, holdout_cutoffs)
    val_preds_df = predict_at_endpoints(
        selected_pipeline,
        holdout_truncated,
        holdout_cutoffs,
        clip_non_negative=clip_preds,
    )
    holdout_metrics = compute_regression_metrics(
        val_preds_df["RUL_raw"].to_numpy(),
        val_preds_df["predicted_RUL"].to_numpy(),
        clip_non_negative=False,
    )

    multi_cutoffs = generate_multi_cutoff_schedule(
        holdout_20_df,
        fractions=tuple(val_proto["multi_cutoff_fractions"]),
        cap=cap,
    )
    multi_stage_df, _ = evaluate_multi_cutoff_checkpoints(
        selected_pipeline, holdout_20_df, multi_cutoffs, clip_non_negative=clip_preds
    )

    # === DESCRIPTIVE MODEL INTERPRETABILITY ===
    print("[Interpretability] Computing permutation and sensor importance...", flush=True)
    feat_imp_df, sensor_imp_df = compute_descriptive_feature_importance(
        selected_pipeline,
        holdout_20_df,
        target_col=raw_col,
        random_seed=int(model_cfg["experiment"]["random_seed"]),
        n_repeats=5,
    )

    # Also record Ridge coefficients and Random Forest native importances on 80 fitting engines
    ridge_best = best_family_specs["ridge"]
    ridge_pipe = build_full_sklearn_pipeline(
        ridge_best, const_tol, winner_near_tol, feature_config
    ).fit(fit_80_df, fit_80_df[winner_target_mode].to_numpy(dtype=np.float64))
    ridge_coefs = pd.DataFrame(
        {
            "feature": ridge_pipe.named_steps["preprocessor"].get_feature_names_out(),
            "coef": ridge_pipe.named_steps["regressor"].coef_,
            "abs_coef": np.abs(ridge_pipe.named_steps["regressor"].coef_),
        }
    ).sort_values("abs_coef", ascending=False)

    rf_best = best_family_specs["random_forest"]
    rf_pipe = build_full_sklearn_pipeline(
        rf_best, const_tol, winner_near_tol, feature_config
    ).fit(fit_80_df, fit_80_df[winner_target_mode].to_numpy(dtype=np.float64))
    rf_imp = pd.DataFrame(
        {
            "feature": rf_pipe.named_steps["preprocessor"].get_feature_names_out(),
            "rf_importance": rf_pipe.named_steps["regressor"].feature_importances_,
        }
    ).sort_values("rf_importance", ascending=False)

    # === SAVE REPORTS & ARTIFACTS ===
    artifacts_cfg = model_cfg["artifacts"]
    for rel_key in (
        "model_comparison_csv",
        "cv_fold_results_csv",
        "ablation_results_csv",
        "validation_predictions_csv",
        "validation_multi_cutoff_csv",
        "selected_model_path",
        "model_metadata_path",
    ):
        (root / artifacts_cfg[rel_key]).parent.mkdir(parents=True, exist_ok=True)

    comparison_df.to_csv(root / artifacts_cfg["model_comparison_csv"], index=False)
    pd.DataFrame(all_fold_rows).to_csv(root / artifacts_cfg["cv_fold_results_csv"], index=False)
    ablation_df = pd.DataFrame(ablation_summaries)
    ablation_df.to_csv(root / artifacts_cfg["ablation_results_csv"], index=False)
    val_preds_df.to_csv(root / artifacts_cfg["validation_predictions_csv"], index=False)
    multi_stage_df.to_csv(root / artifacts_cfg["validation_multi_cutoff_csv"], index=False)

    reports_dir = root / pipe_cfg["paths"]["reports_dir"]
    feat_imp_df.to_csv(reports_dir / "feature_importance.csv", index=False)
    sensor_imp_df.to_csv(reports_dir / "sensor_importance.csv", index=False)
    ridge_coefs.to_csv(reports_dir / "ridge_coefficients.csv", index=False)
    rf_imp.to_csv(reports_dir / "rf_feature_importance.csv", index=False)

    # Generate all 10 Phase 3 figures
    figures_dir = root / pipe_cfg["paths"]["figures_dir"]
    fig_paths = generate_phase3_figures(
        figures_dir=figures_dir,
        model_comparison_df=comparison_df,
        cv_fold_df=pd.DataFrame(all_fold_rows),
        ablation_df=ablation_df,
        val_preds_df=val_preds_df,
        multi_stage_df=multi_stage_df,
        feature_imp_df=feat_imp_df,
        sensor_imp_df=sensor_imp_df,
        selected_pipeline=selected_pipeline,
        val_df=holdout_20_df,
        selected_model_name=winner_name,
    )

    model_path = root / artifacts_cfg["selected_model_path"]
    joblib.dump(selected_pipeline, model_path)

    # Verify reload reproduces identical held-out predictions
    reloaded_pipeline = joblib.load(model_path)
    reloaded_preds_df = predict_at_endpoints(
        reloaded_pipeline,
        holdout_truncated,
        holdout_cutoffs,
        clip_non_negative=clip_preds,
    )
    if not np.allclose(
        val_preds_df["predicted_RUL"].to_numpy(),
        reloaded_preds_df["predicted_RUL"].to_numpy(),
        atol=1e-12,
    ):
        raise AssertionError("Reloaded artifact predictions differ from fitted pipeline!")

    total_runtime_sec = time.perf_counter() - overall_start
    pre_fitted: CausalPreprocessingPipeline = selected_pipeline.named_steps["preprocessor"]
    metadata_payload = {
        "artifact_format_version": "1.0.0",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "development_note": (
            "Selected development model trained on the 80-engine fitting partition of "
            "train_FD001.txt (not yet refitted on all 100 official training engines)."
        ),
        "selected_experiment_name": winner_name,
        "model_family": winner_spec.family,
        "hyperparameters": winner_spec.params,
        "requires_scaling": winner_spec.requires_scaling,
        "target_definition": {
            "training_target": winner_target_mode,
            "cap_cycles": cap if winner_target_mode == capped_col else None,
            "evaluation_reference": raw_col,
            "postprocessing": "clip_non_negative (>= 0.0)",
        },
        "feature_configuration": {
            "feature_mode": winner_spec.feature_mode,
            "near_constant_nunique_tol": winner_near_tol,
            "n_features": len(pre_fitted.get_feature_names_out()),
            "selected_sensors": pre_fitted.selected_sensors_,
            "excluded_sensors": (
                pre_fitted.selector_.excluded_sensors_ if pre_fitted.selector_ is not None else {}
            ),
            "feature_names_ordered": pre_fitted.get_feature_names_out(),
        },
        "random_seed": int(model_cfg["experiment"]["random_seed"]),
        "training_engine_ids": train_ids,
        "validation_engine_ids": val_ids,
        "dataset_provenance": {
            "source_file": "data/raw/train_FD001.txt",
            "sha256": _file_sha256(raw_train_path),
            "official_test_used": False,
        },
        "package_versions": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scikit_learn": sklearn.__version__,
            "joblib": joblib.__version__,
        },
        "cv_metrics_oof_80_engines": {
            "oof_mae": float(winner_row["oof_mae"]),
            "oof_rmse": float(winner_row["oof_rmse"]),
            "oof_r2": float(winner_row["oof_r2"]),
            "oof_mean_signed_error": float(winner_row["oof_mean_signed_error"]),
            "oof_nasa_total": float(winner_row["oof_nasa_total"]),
            "oof_nasa_mean": float(winner_row["oof_nasa_mean"]),
            "fold_mae_mean": float(winner_row["fold_mae_mean"]),
            "fold_mae_std": float(winner_row["fold_mae_std"]),
        },
        "holdout_metrics_20_engines": holdout_metrics,
        "refit_time_sec": refit_time_sec,
        "total_pipeline_runtime_sec": total_runtime_sec,
    }
    with (root / artifacts_cfg["model_metadata_path"]).open("w", encoding="utf-8") as fh:
        json.dump(metadata_payload, fh, indent=2)

    print("=== EngineSense Phase 3 Training & Selection Summary ===")
    print(f"Experiments completed: {len(comparison_df)}")
    print(f"Selected winner (frozen via CV OOF MAE): {winner_name}")
    print(
        f"  CV OOF (n=80): MAE={winner_row['oof_mae']:.3f}, RMSE={winner_row['oof_rmse']:.3f}, "
        f"R2={winner_row['oof_r2']:.3f}, NASA_mean={winner_row['oof_nasa_mean']:.3f}"
    )
    print(
        f"  Held-Out (n=20): MAE={holdout_metrics['mae']:.3f}, RMSE={holdout_metrics['rmse']:.3f}, "
        f"R2={holdout_metrics['r2']:.3f}, NASA_mean={holdout_metrics['nasa_score_mean']:.3f}"
    )
    print(f"Saved artifact verified via reload: {model_path}")
    print(f"Generated {len(fig_paths)} figures under {figures_dir}")
    print(f"Total runtime: {total_runtime_sec:.2f}s")


if __name__ == "__main__":
    main()
