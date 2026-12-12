"""End-to-end Phase 2 leakage-safe data preparation and verification script."""

from __future__ import annotations

from src.config import get_project_root, load_config
from src.data_loader import load_fd001_datasets
from src.features import FeatureConfig
from src.preprocessing import CausalPreprocessingPipeline
from src.splitting import (
    iter_group_kfold,
    save_split_metadata,
    split_train_val_by_engine,
    verify_disjoint_engine_groups,
)
from src.targets import add_rul_targets
from src.validation_protocol import (
    generate_multi_cutoff_schedule,
    generate_primary_validation_cutoffs,
    truncate_trajectories_at_cutoffs,
)


def main() -> None:
    cfg = load_config()
    root = get_project_root()

    train_raw, test_raw, rul_test = load_fd001_datasets(
        raw_dir=root / cfg["paths"]["raw_dir"], validate=True
    )

    cap = int(cfg["targets"]["default_cap"])
    train_with_targets = add_rul_targets(
        train_raw,
        cap=cap,
        raw_col=cfg["targets"]["raw_col"],
        capped_col=cfg["targets"]["capped_col"],
    )

    split_res = split_train_val_by_engine(
        train_with_targets,
        val_size=float(cfg["splitting"]["val_size"]),
        random_seed=int(cfg["splitting"]["random_seed"]),
    )
    verify_disjoint_engine_groups(split_res.train_df, split_res.val_df)

    meta_path = save_split_metadata(
        split_res,
        output_path=root / cfg["paths"]["split_metadata_file"],
        n_cv_folds=int(cfg["splitting"]["n_cv_folds"]),
    )

    feat_cfg = FeatureConfig(
        rolling_windows=tuple(cfg["features"]["rolling_windows"]),
        rolling_stats=tuple(cfg["features"]["rolling_stats"]),
        lags=tuple(cfg["features"]["lags"]),
        diffs=tuple(cfg["features"]["diffs"]),
        include_slope=bool(cfg["features"]["include_slope"]),
        slope_window=int(cfg["features"]["slope_window"]),
        include_cycle=bool(cfg["sensor_selection"]["include_cycle"]),
        early_cycle_strategy=str(cfg["features"]["early_cycle_strategy"]),
    )

    pipe_scaled = CausalPreprocessingPipeline(
        constant_std_tol=float(cfg["sensor_selection"]["constant_std_tol"]),
        near_constant_nunique_tol=cfg["sensor_selection"]["near_constant_nunique_tol"],
        feature_config=feat_cfg,
        scale_features=True,
    ).fit(split_res.train_df, split_res.train_df[cfg["targets"]["capped_col"]])

    X_train, meta_train = pipe_scaled.transform_with_metadata(split_res.train_df)
    X_val_full, meta_val_full = pipe_scaled.transform_with_metadata(split_res.val_df)

    proto_cfg = cfg["validation_protocol"]
    primary_cutoffs = generate_primary_validation_cutoffs(
        split_res.val_df,
        seed=int(proto_cfg["primary_cutoff_seed"]),
        min_cutoff_cycle=int(proto_cfg["min_cutoff_cycle"]),
        min_remaining_cycles=int(proto_cfg["min_remaining_cycles"]),
        low_frac=float(proto_cfg["cutoff_frac_low"]),
        high_frac=float(proto_cfg["cutoff_frac_high"]),
        cap=cap,
    )
    val_truncated = truncate_trajectories_at_cutoffs(split_res.val_df, primary_cutoffs)
    X_val_trunc, meta_val_trunc = pipe_scaled.transform_with_metadata(val_truncated)

    # Extract only the endpoint row (last observed cutoff cycle) per validation engine
    endpoint_mask = (
        meta_val_trunc.groupby("engine_id")["cycle"].transform("max")
        == meta_val_trunc["cycle"]
    )
    X_val_endpoints = X_val_trunc.loc[endpoint_mask].copy()

    multi_cutoffs = generate_multi_cutoff_schedule(
        split_res.val_df,
        fractions=tuple(proto_cfg["multi_cutoff_fractions"]),
        cap=cap,
    )

    # Verify GroupKFold splits on training engines
    cv_summary = [
        (fold, len(fit_ids), len(val_ids))
        for fold, _, _, fit_ids, val_ids in iter_group_kfold(
            split_res.train_df, n_splits=int(cfg["splitting"]["n_cv_folds"])
        )
    ]

    print("=== EngineSense Phase 2 Preparation Summary ===")
    print(f"Official test set kept isolated: {test_raw.shape}, RUL rows={len(rul_test)}")
    print(
        f"Train split: {len(split_res.train_engine_ids)} engines, {len(split_res.train_df)} rows"
    )
    print(
        f"Val split:   {len(split_res.val_engine_ids)} engines, {len(split_res.val_df)} rows"
    )
    print(f"GroupKFold (5 folds on train): {cv_summary}")
    print(f"Split metadata saved to: {meta_path}")
    print(
        f"Selected sensors ({len(pipe_scaled.selector_.selected_sensors_)}): "
        f"{pipe_scaled.selector_.selected_sensors_}"
    )
    print(
        f"Excluded sensors ({len(pipe_scaled.selector_.excluded_sensors_)}): "
        f"{pipe_scaled.selector_.excluded_sensors_}"
    )
    print(f"Engineered feature matrix X_train shape: {X_train.shape}")
    print(f"Engineered full-row X_val shape:       {X_val_full.shape}")
    print(f"Truncated val history shape:           {X_val_trunc.shape}")
    print(f"Primary val endpoints shape:           {X_val_endpoints.shape}")
    print(f"Secondary multi-cutoff schedule rows:  {len(multi_cutoffs)}")


if __name__ == "__main__":
    main()
