"""Final Phase 4 model refitting on all 100 official FD001 training engines."""

from __future__ import annotations

import hashlib
import json
import platform
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import sklearn

from src.config import get_project_root, load_config
from src.data_loader import load_trajectory_file
from src.features import FeatureConfig
from src.models import ModelSpec, build_full_sklearn_pipeline
from src.preprocessing import CausalPreprocessingPipeline
from src.targets import add_rul_targets


def compute_sha256(path: Path) -> str:
    """Compute SHA-256 hex digest of a file on disk."""
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _build_feature_config(pipe_cfg: dict[str, Any]) -> FeatureConfig:
    feat_sec = pipe_cfg["features"]
    return FeatureConfig(
        rolling_windows=tuple(feat_sec["rolling_windows"]),
        rolling_stats=tuple(feat_sec["rolling_stats"]),
        lags=tuple(feat_sec["lags"]),
        diffs=tuple(feat_sec["diffs"]),
        include_slope=bool(feat_sec["include_slope"]),
        slope_window=int(feat_sec["slope_window"]),
        include_cycle=bool(pipe_cfg["sensor_selection"]["include_cycle"]),
        early_cycle_strategy=str(feat_sec["early_cycle_strategy"]),
    )


def get_frozen_final_spec(model_cfg: dict[str, Any]) -> ModelSpec:
    """Return the exact frozen winning ModelSpec selected in Phase 3."""
    target_name = model_cfg["final_evaluation"]["selected_experiment_name"]
    base_name = target_name.replace("__capped125", "")
    for item in model_cfg.get("hist_gb_candidates", []):
        if item["name"] == base_name:
            return ModelSpec(
                name=target_name,
                family="hist_gradient_boosting",
                requires_scaling=False,
                feature_mode="full_causal",
                params=dict(item["params"]),
            )
    raise ValueError(f"Frozen candidate '{base_name}' not found in model_config.yaml.")


def run_final_training(root: Path | None = None) -> dict[str, Any]:
    """Refit the frozen model and frozen baselines on all 100 official training engines."""
    project_root = root or get_project_root()
    pipe_cfg = load_config(project_root / "config" / "pipeline_config.yaml")
    model_cfg = load_config(project_root / "config" / "model_config.yaml")

    raw_train_path = project_root / pipe_cfg["paths"]["raw_dir"] / "train_FD001.txt"
    train_raw = load_trajectory_file(
        raw_train_path, dataset_name="train_FD001", validate=True
    )

    n_engines = int(train_raw["engine_id"].nunique())
    n_rows = int(len(train_raw))
    if n_engines != 100 or n_rows != 20631:
        raise AssertionError(
            f"Expected 100 training engines and 20,631 rows, got {n_engines} engines and {n_rows} rows."
        )

    cap = int(pipe_cfg["targets"]["default_cap"])
    raw_col = str(pipe_cfg["targets"]["raw_col"])
    capped_col = str(pipe_cfg["targets"]["capped_col"])
    train_targeted = add_rul_targets(
        train_raw, cap=cap, raw_col=raw_col, capped_col=capped_col
    )

    const_tol = float(pipe_cfg["sensor_selection"]["constant_std_tol"])
    near_tol = pipe_cfg["sensor_selection"]["near_constant_nunique_tol"]
    feature_config = _build_feature_config(pipe_cfg)

    frozen_spec = get_frozen_final_spec(model_cfg)
    final_pipeline = build_full_sklearn_pipeline(
        spec=frozen_spec,
        constant_std_tol=const_tol,
        near_constant_nunique_tol=near_tol,
        feature_config=feature_config,
    )

    t0 = time.perf_counter()
    final_pipeline.fit(
        train_targeted, train_targeted[capped_col].to_numpy(dtype=np.float64)
    )
    final_train_sec = time.perf_counter() - t0

    # Refit frozen baseline models on all 100 training engines with documented Phase 3 targets
    dummy_spec = ModelSpec(
        name="dummy_median",
        family="dummy",
        requires_scaling=False,
        feature_mode="full_causal",
        params=dict(model_cfg["baselines"]["dummy"][0]["params"]),
    )
    dummy_target = model_cfg["final_evaluation"]["baseline_policies"]["dummy_median"]["training_target"]
    dummy_pipeline = build_full_sklearn_pipeline(
        spec=dummy_spec,
        constant_std_tol=const_tol,
        near_constant_nunique_tol=near_tol,
        feature_config=feature_config,
    )
    t_d0 = time.perf_counter()
    dummy_pipeline.fit(
        train_targeted, train_targeted[dummy_target].to_numpy(dtype=np.float64)
    )
    dummy_train_sec = time.perf_counter() - t_d0

    cycle_spec = ModelSpec(
        name="cycle_only_linear",
        family="cycle_only",
        requires_scaling=True,
        feature_mode="cycle_only",
        params=dict(model_cfg["baselines"]["cycle_only"][0]["params"]),
    )
    cycle_target = model_cfg["final_evaluation"]["baseline_policies"]["cycle_only_linear"]["training_target"]
    cycle_pipeline = build_full_sklearn_pipeline(
        spec=cycle_spec,
        constant_std_tol=const_tol,
        near_constant_nunique_tol=near_tol,
        feature_config=feature_config,
    )
    t_c0 = time.perf_counter()
    cycle_pipeline.fit(
        train_targeted, train_targeted[cycle_target].to_numpy(dtype=np.float64)
    )
    cycle_train_sec = time.perf_counter() - t_c0

    final_cfg = model_cfg["final_evaluation"]
    final_model_path = project_root / final_cfg["final_model_path"]
    final_dummy_path = project_root / final_cfg["final_dummy_baseline_path"]
    final_cycle_path = project_root / final_cfg["final_cycle_baseline_path"]
    final_meta_path = project_root / final_cfg["final_model_metadata_path"]

    for p in (final_model_path, final_dummy_path, final_cycle_path, final_meta_path):
        p.parent.mkdir(parents=True, exist_ok=True)

    joblib.dump(final_pipeline, final_model_path)
    joblib.dump(dummy_pipeline, final_dummy_path)
    joblib.dump(cycle_pipeline, final_cycle_path)

    pre: CausalPreprocessingPipeline = final_pipeline.named_steps["preprocessor"]
    artifact_sha256 = compute_sha256(final_model_path)

    metadata: dict[str, Any] = {
        "artifact_format_version": str(final_cfg["artifact_version"]),
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "artifact_scope": (
            "Final model refitted on all 100 official training engines of train_FD001.txt "
            "(20,631 rows) using the frozen Phase 3 configuration."
        ),
        "safety_disclaimer": (
            "Academic portfolio prototype trained on simulated NASA C-MAPSS FD001 turbofan "
            "data (single operating condition, single HPC fault mode). Not validated for "
            "real-world aircraft maintenance or safety-critical deployment."
        ),
        "selected_experiment_name": frozen_spec.name,
        "model_family": frozen_spec.family,
        "hyperparameters": frozen_spec.params,
        "requires_scaling": frozen_spec.requires_scaling,
        "target_definition": {
            "training_target": capped_col,
            "cap_cycles": cap,
            "evaluation_reference": raw_col,
            "postprocessing": "clip_non_negative (>= 0.0)",
        },
        "feature_configuration": {
            "feature_mode": frozen_spec.feature_mode,
            "near_constant_nunique_tol": near_tol,
            "n_features": len(pre.get_feature_names_out()),
            "selected_sensors": pre.selected_sensors_,
            "excluded_sensors": (
                pre.selector_.excluded_sensors_ if pre.selector_ is not None else {}
            ),
            "feature_names_ordered": pre.get_feature_names_out(),
            "requires_complete_history_from_cycle_1": True,
        },
        "random_seed": int(model_cfg["experiment"]["random_seed"]),
        "training_partition": {
            "n_engines": n_engines,
            "n_rows": n_rows,
            "engine_ids": sorted(int(x) for x in train_targeted["engine_id"].unique()),
        },
        "dataset_provenance": {
            "train_source_file": "data/raw/train_FD001.txt",
            "train_sha256": compute_sha256(raw_train_path),
        },
        "artifact_paths": {
            "final_model_path": final_cfg["final_model_path"],
            "final_model_sha256": artifact_sha256,
        },
        "package_versions": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scikit_learn": sklearn.__version__,
            "joblib": joblib.__version__,
        },
        "training_runtimes_sec": {
            "final_model": final_train_sec,
            "dummy_median_baseline": dummy_train_sec,
            "cycle_only_baseline": cycle_train_sec,
        },
        "recreation_command": "python -m src.final_train",
    }

    with final_meta_path.open("w", encoding="utf-8") as fh:
        json.dump(metadata, fh, indent=2)

    return metadata


def main() -> None:
    meta = run_final_training()
    print("=== EngineSense Phase 4 Final Refit Summary ===")
    print(
        f"Refitted {meta['selected_experiment_name']} on "
        f"{meta['training_partition']['n_engines']} engines "
        f"({meta['training_partition']['n_rows']:,} rows)"
    )
    print(f"Selected sensors ({len(meta['feature_configuration']['selected_sensors'])}): {meta['feature_configuration']['selected_sensors']}")
    print(f"Excluded sensors: {meta['feature_configuration']['excluded_sensors']}")
    print(f"Final feature count: {meta['feature_configuration']['n_features']}")
    print(f"Final model training runtime: {meta['training_runtimes_sec']['final_model']:.3f}s")
    print(f"Artifact SHA-256: {meta['artifact_paths']['final_model_sha256']}")


if __name__ == "__main__":
    main()
