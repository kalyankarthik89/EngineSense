"""Unit and Streamlit AppTest integration tests for the EngineSense dashboard."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from app.data_service import (
    apply_whatif_categories,
    build_example_csv_bytes,
    compute_engine_sensor_features,
    compute_fleet_kpis,
    compute_historical_engine_replay,
    filter_fleet_dataframe,
    load_cached_final_model,
    load_csv_report,
    parse_uploaded_sensor_file,
)
from src.config import get_project_root
from src.models import ModelSpec, build_full_sklearn_pipeline
from src.schema import ALL_COLUMNS, SENSOR_COLUMNS
from src.targets import add_rul_targets
from src.validation import DatasetValidationError


def _make_fixture_trajectories(n_engines: int = 3, n_cycles: int = 25) -> pd.DataFrame:
    rows = []
    rng = np.random.default_rng(42)
    for eid in range(1, n_engines + 1):
        for cyc in range(1, n_cycles + 1):
            row: dict[str, float | int] = {
                "engine_id": eid,
                "cycle": cyc,
                "op_setting_1": 0.0,
                "op_setting_2": 0.0,
                "op_setting_3": 100.0,
            }
            for idx, col in enumerate(SENSOR_COLUMNS):
                if idx in (0, 4, 9, 15, 17, 18):
                    row[col] = 500.0 + idx
                else:
                    row[col] = 100.0 + 0.5 * cyc + 0.01 * rng.normal()
            rows.append(row)
    return pd.DataFrame(rows, columns=ALL_COLUMNS)


def _make_tiny_pipeline(df: pd.DataFrame):
    targeted = add_rul_targets(df, cap=15)
    spec = ModelSpec(
        name="tiny_hgb",
        family="hist_gradient_boosting",
        requires_scaling=False,
        feature_mode="full_causal",
        params={"max_iter": 10, "max_leaf_nodes": 7, "min_samples_leaf": 5, "random_state": 42},
    )
    return build_full_sklearn_pipeline(spec).fit(
        targeted, targeted["RUL_capped"].to_numpy(dtype=np.float64)
    )


def test_fleet_kpis_filtering_and_whatif_categories() -> None:
    df = pd.DataFrame(
        {
            "engine_id": [1, 2, 3, 4],
            "latest_cycle": [50, 80, 120, 140],
            "predicted_rul": [15.0, 45.0, 75.0, 110.0],
            "predicted_health_category": ["Critical", "Watch", "Healthy", "Healthy"],
            "model_version": ["1.0.0"] * 4,
        }
    )
    kpis = compute_fleet_kpis(df, total_sensor_records=390)
    assert kpis["total_engines"] == 4
    assert kpis["total_records"] == 390
    assert kpis["critical_count"] == 1
    assert kpis["watch_count"] == 1
    assert kpis["healthy_count"] == 2
    assert kpis["min_predicted_rul"] == pytest.approx(15.0)
    assert kpis["mean_predicted_rul"] == pytest.approx(61.25)
    assert kpis["median_predicted_rul"] == pytest.approx(60.0)

    whatif = apply_whatif_categories(df, critical_max_rul=50.0, watch_max_rul=80.0)
    assert whatif["predicted_health_category"].tolist() == ["Critical", "Critical", "Watch", "Healthy"]
    assert np.allclose(whatif["predicted_rul"], df["predicted_rul"])

    with pytest.raises(ValueError):
        apply_whatif_categories(df, critical_max_rul=60.0, watch_max_rul=50.0)

    filtered = filter_fleet_dataframe(df, engine_ids=[2, 3], categories=["Watch", "Healthy"], rul_range=(40.0, 80.0))
    assert filtered["engine_id"].tolist() == [2, 3]


def test_sensor_history_extraction_and_historical_replay_causality() -> None:
    df = _make_fixture_trajectories(n_engines=2, n_cycles=25)
    pipe = _make_tiny_pipeline(df)

    sensor_feats = compute_engine_sensor_features(df, engine_ids=[1], sensor_col="s11_Ps30")
    assert len(sensor_feats) == 25
    assert "s11_Ps30_roll_mean_10" in sensor_feats.columns
    assert "s11_Ps30_roll_slope_10" in sensor_feats.columns

    # Historical replay at cutoff cycle=12 must be invariant to sensor perturbations at cycles > 12
    replay_orig, summary_orig = compute_historical_engine_replay(
        df, engine_id=1, max_cycle=12, pipeline=pipe
    )
    df_future_corrupted = df.copy()
    mask_future = (df_future_corrupted["engine_id"] == 1) & (df_future_corrupted["cycle"] > 12)
    df_future_corrupted.loc[mask_future, "s11_Ps30"] = 99999.0
    df_future_corrupted.loc[mask_future, "s4_T50"] = -5000.0

    replay_corrupt, summary_corrupt = compute_historical_engine_replay(
        df_future_corrupted, engine_id=1, max_cycle=12, pipeline=pipe
    )
    pd.testing.assert_frame_equal(replay_orig, replay_corrupt)
    pd.testing.assert_frame_equal(summary_orig, summary_corrupt)


def test_upload_parsing_and_invalid_input_rejection() -> None:
    df = _make_fixture_trajectories(n_engines=2, n_cycles=10)
    csv_bytes = build_example_csv_bytes(df, engine_ids=(1, 2))
    parsed = parse_uploaded_sensor_file(csv_bytes, "sample.csv")
    assert parsed.shape == (20, 26)

    # Empty file rejected
    with pytest.raises(DatasetValidationError, match="empty"):
        parse_uploaded_sensor_file(b"", "empty.csv")

    # Arbitrary binary / .joblib extension rejected
    with pytest.raises(ValueError, match="Unsupported file type"):
        parse_uploaded_sensor_file(b"pickle-bytes", "malicious.joblib")

    # Size limit rejected
    with pytest.raises(ValueError, match="size limit"):
        parse_uploaded_sensor_file(csv_bytes, "sample.csv", max_bytes=50)

    # Row limit rejected
    with pytest.raises(ValueError, match="record limit"):
        parse_uploaded_sensor_file(csv_bytes, "sample.csv", max_rows=5)

    # Target leakage column rejected
    bad_df = df.copy()
    bad_df["RUL_raw"] = 5
    with pytest.raises(DatasetValidationError, match="target columns"):
        parse_uploaded_sensor_file(bad_df.to_csv(index=False).encode("utf-8"), "bad.csv")


def test_missing_reports_and_missing_model_graceful_handling(tmp_path: Path) -> None:
    df, err_csv = load_csv_report("reports/nonexistent.csv", root_str=str(tmp_path))
    assert df is None and "Missing report file" in str(err_csv)

    pipe, meta, err_model = load_cached_final_model("models/missing.joblib", root_str=str(tmp_path))
    assert pipe is None and meta is None and err_model is not None


def test_streamlit_apptest_smoke_all_six_pages() -> None:
    """Smoke-test all 6 dashboard pages using Streamlit AppTest (no model retraining)."""
    root = get_project_root()
    app_path = str(root / "app" / "streamlit_app.py")
    meta_before = (root / "models" / "final_model_metadata.json").stat().st_mtime

    at = AppTest.from_file(app_path, default_timeout=20)
    at.run()
    assert not at.exception
    assert any("Fleet Overview" in h.value for h in at.markdown)

    # Navigate through all remaining 5 sidebar pages
    for page_name in [
        "Individual Engine Analysis",
        "Sensor Analytics",
        "Model Evaluation",
        "Batch Prediction",
        "Methodology & Project Info",
    ]:
        at.sidebar.radio[0].set_value(page_name).run()
        assert not at.exception, f"Exception on page {page_name}: {at.exception}"

    # Verify startup & navigation never modified or retrained final_model_metadata.json
    meta_after = (root / "models" / "final_model_metadata.json").stat().st_mtime
    assert meta_before == meta_after
