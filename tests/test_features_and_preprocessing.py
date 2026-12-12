"""Unit tests for causal time-series features and leakage-safe preprocessing."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.features import FeatureConfig, build_causal_features
from src.preprocessing import CausalPreprocessingPipeline, TrainFittedSensorSelector
from src.targets import add_rul_targets


def _make_sensor_fixture() -> pd.DataFrame:
    """Create a 2-engine controlled fixture with constant, near-constant, and trending sensors."""
    rows = []
    # Engine 1: 8 cycles, s_trend = [10, 12, 14, 16, 18, 20, 22, 24]
    for cyc in range(1, 9):
        rows.append(
            {
                "engine_id": 1,
                "cycle": cyc,
                "s_const": 500.0,
                "s_near_const": 21.61 if cyc < 7 else 21.60,
                "s_trend": float(8 + 2 * cyc),
            }
        )
    # Engine 2: 7 cycles with distinctly shifted baseline to catch cross-engine bleed
    for cyc in range(1, 8):
        rows.append(
            {
                "engine_id": 2,
                "cycle": cyc,
                "s_const": 500.0,
                "s_near_const": 21.61,
                "s_trend": float(1000 + 5 * cyc),
            }
        )
    return pd.DataFrame(rows)


def test_rolling_lag_diff_slope_and_early_cycle_correctness() -> None:
    df = _make_sensor_fixture()
    cfg = FeatureConfig(
        rolling_windows=(5,),
        rolling_stats=("mean", "std"),
        lags=(1, 5),
        diffs=(1, 5),
        include_slope=True,
        slope_window=10,
        include_cycle=True,
    )
    feats, meta = build_causal_features(df, sensor_cols=["s_trend"], config=cfg)

    assert not feats.isna().any().any()
    assert meta["engine_id"].tolist() == df["engine_id"].tolist()

    # Engine 1 cycle 1 (index 0): s_trend = 10
    assert feats.loc[0, "s_trend_roll_mean_5"] == pytest.approx(10.0)
    assert feats.loc[0, "s_trend_roll_std_5"] == pytest.approx(0.0)
    assert feats.loc[0, "s_trend_lag_1"] == pytest.approx(10.0)
    assert feats.loc[0, "s_trend_lag_5"] == pytest.approx(10.0)
    assert feats.loc[0, "s_trend_diff_1"] == pytest.approx(0.0)
    assert feats.loc[0, "s_trend_diff_5"] == pytest.approx(0.0)
    assert feats.loc[0, "s_trend_roll_slope_10"] == pytest.approx(0.0)

    # Engine 1 cycle 3 (index 2): s_trend = [10, 12, 14]
    assert feats.loc[2, "s_trend_roll_mean_5"] == pytest.approx(12.0)
    assert feats.loc[2, "s_trend_roll_std_5"] == pytest.approx(2.0)
    assert feats.loc[2, "s_trend_lag_1"] == pytest.approx(12.0)
    assert feats.loc[2, "s_trend_lag_5"] == pytest.approx(10.0)  # clamped to cycle 1
    assert feats.loc[2, "s_trend_diff_1"] == pytest.approx(2.0)
    assert feats.loc[2, "s_trend_diff_5"] == pytest.approx(4.0)
    assert feats.loc[2, "s_trend_roll_slope_10"] == pytest.approx(2.0)

    # Engine 1 cycle 7 (index 6): trailing 5 cycles are [14, 16, 18, 20, 22], value=22
    assert feats.loc[6, "s_trend_roll_mean_5"] == pytest.approx(18.0)
    assert feats.loc[6, "s_trend_lag_5"] == pytest.approx(12.0)  # cycle 2
    assert feats.loc[6, "s_trend_diff_5"] == pytest.approx(10.0)  # 22 - 12
    assert feats.loc[6, "s_trend_roll_slope_10"] == pytest.approx(2.0)


def test_no_cross_engine_contamination() -> None:
    df = _make_sensor_fixture()
    cfg = FeatureConfig(
        rolling_windows=(5,),
        rolling_stats=("mean", "std"),
        lags=(1, 5),
        diffs=(1, 5),
        include_slope=True,
        slope_window=10,
    )
    feats_orig, _ = build_causal_features(df, sensor_cols=["s_trend"], config=cfg)

    # Engine 2 cycle 1 (index 8) must use its own initial reading (1005.0), never Engine 1's (24.0)
    assert feats_orig.loc[8, "s_trend_roll_mean_5"] == pytest.approx(1005.0)
    assert feats_orig.loc[8, "s_trend_lag_1"] == pytest.approx(1005.0)
    assert feats_orig.loc[8, "s_trend_diff_1"] == pytest.approx(0.0)

    # Corrupt Engine 2 readings and confirm Engine 1 rows stay identical
    df_mod = df.copy()
    df_mod.loc[df_mod["engine_id"] == 2, "s_trend"] = -9999.0
    feats_mod, _ = build_causal_features(df_mod, sensor_cols=["s_trend"], config=cfg)
    pd.testing.assert_frame_equal(
        feats_orig.loc[df["engine_id"] == 1],
        feats_mod.loc[df_mod["engine_id"] == 1],
    )


def test_strict_causality_future_perturbation_and_truncation() -> None:
    df = _make_sensor_fixture()
    cfg = FeatureConfig(
        rolling_windows=(5, 10, 20),
        rolling_stats=("mean", "std"),
        lags=(1, 5),
        diffs=(1, 5),
        include_slope=True,
        slope_window=10,
    )
    feats_full, _ = build_causal_features(df, sensor_cols=["s_trend"], config=cfg)

    # Perturb Engine 1 strictly AFTER cycle t=4
    t_cutoff = 4
    df_perturbed = df.copy()
    mask_future = (df_perturbed["engine_id"] == 1) & (df_perturbed["cycle"] > t_cutoff)
    df_perturbed.loc[mask_future, "s_trend"] = 999999.0
    feats_perturbed, _ = build_causal_features(
        df_perturbed, sensor_cols=["s_trend"], config=cfg
    )

    mask_past = (df["engine_id"] == 1) & (df["cycle"] <= t_cutoff)
    pd.testing.assert_frame_equal(
        feats_full.loc[mask_past],
        feats_perturbed.loc[mask_past],
    )

    # Truncating Engine 1 at cycle t=4 must also yield identical features up to t=4
    df_trunc = df.loc[~mask_future].copy()
    feats_trunc, _ = build_causal_features(df_trunc, sensor_cols=["s_trend"], config=cfg)
    mask_trunc_e1 = df_trunc["engine_id"] == 1
    pd.testing.assert_frame_equal(
        feats_full.loc[mask_past].reset_index(drop=True),
        feats_trunc.loc[mask_trunc_e1].reset_index(drop=True),
    )


def test_train_fitted_sensor_selector_and_target_exclusion() -> None:
    df = _make_sensor_fixture()
    train_df = df[df["engine_id"] == 1].copy()
    val_df = df[df["engine_id"] == 2].copy()

    # Even if val_df had variance on s_const, fitting on train_df drops s_const
    val_df.loc[val_df.index[-1], "s_const"] = 505.0

    sel_keep_near = TrainFittedSensorSelector(
        candidate_sensors=["s_const", "s_near_const", "s_trend"],
        near_constant_nunique_tol=None,
    ).fit(train_df)
    assert sel_keep_near.selected_sensors_ == ["s_near_const", "s_trend"]
    assert "s_const" in sel_keep_near.excluded_sensors_

    sel_drop_near = TrainFittedSensorSelector(
        candidate_sensors=["s_const", "s_near_const", "s_trend"],
        near_constant_nunique_tol=2,
    ).fit(train_df)
    assert sel_drop_near.selected_sensors_ == ["s_trend"]
    assert "s_near_const" in sel_drop_near.excluded_sensors_

    # Target columns must never pass through build_causal_features
    with pytest.raises(ValueError, match="Forbidden column"):
        build_causal_features(df, sensor_cols=["RUL_raw"])
    with pytest.raises(ValueError, match="Forbidden column"):
        build_causal_features(df, sensor_cols=["engine_id"])


def test_preprocessing_pipeline_ordering_scaling_and_target_stripping() -> None:
    df = add_rul_targets(_make_sensor_fixture(), cap=5)
    train_df = df[df["engine_id"] == 1].copy()
    val_df = df[df["engine_id"] == 2].copy()

    pipe_scaled = CausalPreprocessingPipeline(
        candidate_sensors=["s_const", "s_near_const", "s_trend"],
        near_constant_nunique_tol=2,
        scale_features=True,
    ).fit(train_df, train_df["RUL_capped"])

    pipe_unscaled = CausalPreprocessingPipeline(
        candidate_sensors=["s_const", "s_near_const", "s_trend"],
        near_constant_nunique_tol=2,
        scale_features=False,
    ).fit(train_df, train_df["RUL_capped"])

    X_train_scaled = pipe_scaled.transform(train_df)
    X_val_scaled = pipe_scaled.transform(val_df)
    X_val_unscaled = pipe_unscaled.transform(val_df)

    # Target and engine_id columns excluded; stable feature ordering preserved
    for col in ("engine_id", "RUL_raw", "RUL_capped"):
        assert col not in X_train_scaled.columns
        assert col not in X_val_scaled.columns
    assert list(X_train_scaled.columns) == list(X_val_scaled.columns)
    assert list(X_val_scaled.columns) == pipe_scaled.get_feature_names_out()

    # Scaled train features have ~zero mean; unscaled keeps raw physical units
    assert np.allclose(X_train_scaled.mean(axis=0), 0.0, atol=1e-12)
    assert X_val_unscaled["s_trend"].iloc[0] == pytest.approx(1005.0)

    # Shuffling input rows preserves exact feature mapping per row
    val_shuffled = val_df.sample(frac=1.0, random_state=42)
    X_val_shuf, meta_shuf = pipe_unscaled.transform_with_metadata(val_shuffled)
    order = np.argsort(meta_shuf["cycle"].to_numpy())
    realigned = X_val_shuf.iloc[order]
    pd.testing.assert_frame_equal(
        X_val_unscaled.reset_index(drop=True),
        realigned.reset_index(drop=True),
    )
