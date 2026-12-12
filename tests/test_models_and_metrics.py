"""Unit tests for Phase 3 metrics, model pipelines, endpoint evaluation, and artifacts."""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

from src.config import load_config
from src.evaluate import extract_endpoint_indices, predict_at_endpoints
from src.metrics import (
    clip_non_negative_predictions,
    compute_nasa_phm_score,
    compute_regression_metrics,
)
from src.models import ModelSpec, build_full_sklearn_pipeline, load_model_candidates
from src.schema import SENSOR_COLUMNS
from src.splitting import iter_saved_cv_folds, split_train_val_by_engine
from src.targets import add_rul_targets
from src.validation_protocol import (
    generate_primary_validation_cutoffs,
    truncate_trajectories_at_cutoffs,
)


def _make_synthetic_fleet(n_engines: int = 8, cycles_per_engine: int = 35) -> pd.DataFrame:
    """Small deterministic fixture with degrading sensors for fast unit tests."""
    rows = []
    rng = np.random.default_rng(42)
    for eid in range(1, n_engines + 1):
        for cyc in range(1, cycles_per_engine + 1):
            row: dict[str, float | int] = {"engine_id": eid, "cycle": cyc}
            for idx, col in enumerate(SENSOR_COLUMNS):
                if idx in (0, 4, 9, 15, 17, 18):
                    row[col] = 100.0 + idx  # constant sensors
                else:
                    row[col] = 500.0 + 0.5 * cyc + 0.01 * rng.normal()
            rows.append(row)
    return add_rul_targets(pd.DataFrame(rows), cap=20)


def test_mae_rmse_signed_error_and_non_negative_clipping() -> None:
    y_true = np.array([10.0, 20.0, 30.0])
    y_pred_raw = np.array([-5.0, 25.0, 20.0])

    clipped = clip_non_negative_predictions(y_pred_raw)
    assert np.allclose(clipped, [0.0, 25.0, 20.0])

    metrics = compute_regression_metrics(y_true, y_pred_raw, clip_non_negative=True)
    # Clipped errors: [0-10=-10, 25-20=+5, 20-30=-10]
    assert metrics["mae"] == pytest.approx((10.0 + 5.0 + 10.0) / 3.0)
    assert metrics["rmse"] == pytest.approx(np.sqrt((100.0 + 25.0 + 100.0) / 3.0))
    assert metrics["mean_signed_error"] == pytest.approx((-10.0 + 5.0 - 10.0) / 3.0)
    assert metrics["overestimation_rate"] == pytest.approx(1.0 / 3.0)
    assert metrics["underestimation_rate"] == pytest.approx(2.0 / 3.0)


def test_nasa_asymmetric_score_penalizes_late_predictions_more_and_is_overflow_safe() -> None:
    y_true = np.array([50.0])
    _, early_mean, _ = compute_nasa_phm_score(y_true, np.array([40.0]))  # d = -10 -> exp(10/13)-1
    _, late_mean, _ = compute_nasa_phm_score(y_true, np.array([60.0]))   # d = +10 -> exp(10/10)-1

    assert early_mean == pytest.approx(np.expm1(10.0 / 13.0))
    assert late_mean == pytest.approx(np.expm1(1.0))
    assert late_mean > early_mean

    # Overflow guard handles extreme errors cleanly without NaN/Inf
    total_ext, mean_ext, n_clipped = compute_nasa_phm_score(
        np.array([0.0]), np.array([20000.0])
    )
    assert np.isfinite(total_ext) and np.isfinite(mean_ext)
    assert n_clipped == 1


@pytest.mark.parametrize(
    "family,requires_scaling,feature_mode,params",
    [
        ("dummy", False, "full_causal", {"strategy": "median"}),
        ("cycle_only", True, "cycle_only", {}),
        ("ridge", True, "full_causal", {"alpha": 1.0, "random_state": 42}),
        ("random_forest", False, "full_causal", {"n_estimators": 10, "max_depth": 4, "random_state": 42}),
        ("hist_gradient_boosting", False, "full_causal", {"max_iter": 15, "max_leaf_nodes": 7, "random_state": 42}),
    ],
)
def test_model_fitting_no_leakage_and_endpoint_extraction(
    family: str,
    requires_scaling: bool,
    feature_mode: str,
    params: dict,
) -> None:
    df = _make_synthetic_fleet(n_engines=8, cycles_per_engine=35)
    split = split_train_val_by_engine(df, val_size=0.25, random_seed=42)

    spec = ModelSpec(
        name=f"test_{family}",
        family=family,
        requires_scaling=requires_scaling,
        feature_mode=feature_mode,
        params=params,
    )
    pipe = build_full_sklearn_pipeline(spec).fit(
        split.train_df, split.train_df["RUL_raw"].to_numpy(dtype=np.float64)
    )

    pre = pipe.named_steps["preprocessor"]
    feat_names = pre.get_feature_names_out()
    assert "engine_id" not in feat_names
    assert not any(c in feat_names for c in ("RUL_raw", "RUL_capped"))

    cutoffs = generate_primary_validation_cutoffs(
        split.val_df, seed=42, min_cutoff_cycle=10, min_remaining_cycles=5, cap=20
    )
    truncated = truncate_trajectories_at_cutoffs(split.val_df, cutoffs)
    preds_df = predict_at_endpoints(pipe, truncated, cutoffs, clip_non_negative=True)

    assert len(preds_df) == len(split.val_engine_ids)
    assert preds_df["engine_id"].tolist() == sorted(split.val_engine_ids)
    assert (preds_df["predicted_RUL"] >= 0.0).all()

    # Verify index extraction checks alignment strictly
    _, meta = pre.transform_with_metadata(truncated)
    idx, aligned = extract_endpoint_indices(meta, cutoffs)
    assert len(idx) == len(cutoffs)
    assert (aligned["cycle"] == aligned["cutoff_cycle"]).all()


def test_identical_endpoints_and_engine_separation_in_saved_folds() -> None:
    df = _make_synthetic_fleet(n_engines=10, cycles_per_engine=35)
    c1 = generate_primary_validation_cutoffs(df, seed=42, min_cutoff_cycle=10, min_remaining_cycles=5)
    c2 = generate_primary_validation_cutoffs(df, seed=42, min_cutoff_cycle=10, min_remaining_cycles=5)
    pd.testing.assert_frame_equal(c1, c2)

    # Verify saved split_metadata.json yields disjoint engine folds on matching train IDs
    model_cfg = load_config("config/model_config.yaml")
    candidates = load_model_candidates(model_cfg)
    assert len(candidates) >= 15

    # Build minimal dummy dataframe covering exact saved 80 train engine IDs
    from src.splitting import load_split_metadata

    split_meta = load_split_metadata(model_cfg["cv_protocol"]["reuse_split_metadata"])
    tiny_rows = [
        {"engine_id": eid, "cycle": 1} for eid in split_meta["train_engine_ids"]
    ]
    tiny_train = pd.DataFrame(tiny_rows)
    seen_val: list[int] = []
    for _, fit_df, val_df, fit_ids, val_ids in iter_saved_cv_folds(
        tiny_train, model_cfg["cv_protocol"]["reuse_split_metadata"]
    ):
        assert set(fit_ids).isdisjoint(set(val_ids))
        assert set(fit_df["engine_id"]).isdisjoint(set(val_df["engine_id"]))
        seen_val.extend(val_ids)
    assert sorted(seen_val) == sorted(split_meta["train_engine_ids"])


def test_model_artifact_save_load_and_prediction_consistency(tmp_path: Path) -> None:
    df = _make_synthetic_fleet(n_engines=6, cycles_per_engine=35)
    split = split_train_val_by_engine(df, val_size=0.33, random_seed=42)

    spec = ModelSpec(
        name="test_hgb",
        family="hist_gradient_boosting",
        requires_scaling=False,
        feature_mode="full_causal",
        params={"max_iter": 20, "max_leaf_nodes": 7, "random_state": 42},
    )
    pipe = build_full_sklearn_pipeline(spec).fit(
        split.train_df, split.train_df["RUL_capped"].to_numpy(dtype=np.float64)
    )

    cutoffs = generate_primary_validation_cutoffs(
        split.val_df, seed=42, min_cutoff_cycle=10, min_remaining_cycles=5, cap=20
    )
    truncated = truncate_trajectories_at_cutoffs(split.val_df, cutoffs)
    preds_before = predict_at_endpoints(pipe, truncated, cutoffs)

    artifact_path = tmp_path / "model.joblib"
    joblib.dump(pipe, artifact_path)
    reloaded = joblib.load(artifact_path)
    preds_after = predict_at_endpoints(reloaded, truncated, cutoffs)

    pd.testing.assert_frame_equal(preds_before, preds_after)
