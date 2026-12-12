"""Unit and integration tests for Phase 4 final evaluation, inference, and CLI."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

from src.config import get_project_root
from src.final_evaluate import compute_rul_band_metrics
from src.models import ModelSpec, build_full_sklearn_pipeline
from src.predict import (
    classify_health_category,
    load_inference_input,
    load_trusted_model,
    main as predict_cli_main,
    predict_last_cycle_rul,
    save_predictions,
)
from src.schema import ALL_COLUMNS, SENSOR_COLUMNS
from src.targets import add_rul_targets
from src.validation import DatasetValidationError


def _make_inference_fixture(n_engines: int = 3, cycles: tuple[int, ...] = (12, 15, 10)) -> pd.DataFrame:
    rows = []
    rng = np.random.default_rng(42)
    for eid_idx, n_cyc in enumerate(cycles[:n_engines], start=1):
        for cyc in range(1, n_cyc + 1):
            row: dict[str, float | int] = {
                "engine_id": eid_idx,
                "cycle": cyc,
                "op_setting_1": 0.0,
                "op_setting_2": 0.0,
                "op_setting_3": 100.0,
            }
            for s_idx, col in enumerate(SENSOR_COLUMNS):
                if s_idx in (0, 4, 9, 15, 17, 18):
                    row[col] = 500.0 + s_idx
                else:
                    row[col] = 100.0 + 0.4 * cyc + 0.02 * rng.normal()
            rows.append(row)
    return pd.DataFrame(rows, columns=ALL_COLUMNS)


def _train_tiny_trusted_artifact(model_dir: Path) -> Path:
    train_df = add_rul_targets(_make_inference_fixture(n_engines=3, cycles=(18, 20, 16)), cap=12)
    spec = ModelSpec(
        name="tiny_hgb",
        family="hist_gradient_boosting",
        requires_scaling=False,
        feature_mode="full_causal",
        params={"max_iter": 10, "max_leaf_nodes": 7, "min_samples_leaf": 5, "random_state": 42},
    )
    pipe = build_full_sklearn_pipeline(spec).fit(
        train_df, train_df["RUL_capped"].to_numpy(dtype=np.float64)
    )
    model_path = model_dir / "tiny_model.joblib"
    joblib.dump(pipe, model_path)
    (model_dir / "tiny_model_metadata.json").write_text(
        json.dumps({"artifact_format_version": "1.0.0", "selected_experiment_name": "tiny_hgb"}),
        encoding="utf-8",
    )
    return model_path


def test_health_category_boundaries_and_validation() -> None:
    assert classify_health_category(0.0, 30.0, 60.0) == "Critical"
    assert classify_health_category(30.0, 30.0, 60.0) == "Critical"
    assert classify_health_category(30.01, 30.0, 60.0) == "Watch"
    assert classify_health_category(60.0, 30.0, 60.0) == "Watch"
    assert classify_health_category(60.01, 30.0, 60.0) == "Healthy"

    with pytest.raises(ValueError):
        classify_health_category(10.0, critical_max_rul=-1.0, watch_max_rul=60.0)
    with pytest.raises(ValueError):
        classify_health_category(10.0, critical_max_rul=60.0, watch_max_rul=60.0)


def test_single_and_multi_engine_inference_and_target_independence(tmp_path: Path) -> None:
    model_path = _train_tiny_trusted_artifact(tmp_path)
    pipe, meta = load_trusted_model(model_path, trusted_dir=tmp_path)

    batch_df = _make_inference_fixture(n_engines=3, cycles=(10, 14, 8))
    assert not any(c.startswith("RUL") for c in batch_df.columns)

    preds_multi = predict_last_cycle_rul(
        batch_df,
        pipeline=pipe,
        model_version=str(meta["artifact_format_version"]),
    )
    assert list(preds_multi.columns) == [
        "engine_id",
        "latest_cycle",
        "predicted_rul",
        "predicted_health_category",
        "model_version",
    ]
    assert preds_multi["engine_id"].tolist() == [1, 2, 3]
    assert preds_multi["latest_cycle"].tolist() == [10, 14, 8]
    assert (preds_multi["predicted_rul"] >= 0.0).all()

    # Single-engine inference matches corresponding row from multi-engine batch
    single_df = batch_df[batch_df["engine_id"] == 2].copy()
    preds_single = predict_last_cycle_rul(single_df, pipeline=pipe, model_version="1.0.0")
    assert len(preds_single) == 1
    assert preds_single.loc[0, "predicted_rul"] == pytest.approx(
        preds_multi.loc[preds_multi["engine_id"] == 2, "predicted_rul"].iloc[0]
    )


def test_inference_rejects_malformed_csv_missing_cycle1_targets_and_untrusted_model(
    tmp_path: Path,
) -> None:
    model_path = _train_tiny_trusted_artifact(tmp_path)
    pipe, _ = load_trusted_model(model_path, trusted_dir=tmp_path)

    # Untrusted directory refusal
    with pytest.raises(ValueError, match="untrusted artifact"):
        load_trusted_model(model_path, trusted_dir=get_project_root() / "models")

    # Missing cycle 1 rejected
    bad_start = _make_inference_fixture(n_engines=1, cycles=(5,))
    bad_start = bad_start[bad_start["cycle"] > 1].copy()
    with pytest.raises(DatasetValidationError, match="contiguous starting at 1"):
        predict_last_cycle_rul(bad_start, pipeline=pipe)

    # CSV with target leakage column rejected
    csv_with_target = tmp_path / "with_target.csv"
    df = _make_inference_fixture(n_engines=1, cycles=(5,))
    df["RUL_raw"] = 10
    df.to_csv(csv_with_target, index=False)
    with pytest.raises(DatasetValidationError, match="target columns"):
        load_inference_input(csv_with_target)

    # CSV missing required schema column rejected
    csv_missing_col = tmp_path / "missing_col.csv"
    df.drop(columns=["RUL_raw", "s21_W32"]).to_csv(csv_missing_col, index=False)
    with pytest.raises(DatasetValidationError, match="missing required columns"):
        load_inference_input(csv_missing_col)

    # Valid CSV passes cleanly
    valid_csv = tmp_path / "valid.csv"
    _make_inference_fixture(n_engines=2, cycles=(6, 7)).to_csv(valid_csv, index=False)
    loaded_csv = load_inference_input(valid_csv)
    assert loaded_csv.shape == (13, 26)


def test_csv_json_output_consistency_and_cli(tmp_path: Path) -> None:
    model_path = _train_tiny_trusted_artifact(tmp_path)
    pipe, _ = load_trusted_model(model_path, trusted_dir=tmp_path)
    df = _make_inference_fixture(n_engines=2, cycles=(7, 9))
    preds = predict_last_cycle_rul(df, pipeline=pipe, model_version="1.0.0")

    csv_out = save_predictions(preds, tmp_path / "preds.csv")
    json_out = save_predictions(preds, tmp_path / "preds.json", metadata={"n_input_rows": len(df)})

    csv_loaded = pd.read_csv(csv_out)
    json_payload = json.loads(json_out.read_text(encoding="utf-8"))
    json_loaded = pd.DataFrame(json_payload["predictions"])

    assert json_payload["n_engines"] == 2
    assert json_payload["n_input_rows"] == 16
    assert csv_loaded["engine_id"].tolist() == json_loaded["engine_id"].tolist()
    assert np.allclose(csv_loaded["predicted_rul"], json_loaded["predicted_rul"])

    # CLI error handling on missing input returns non-zero exit code
    rc_bad = predict_cli_main(
        ["--input", str(tmp_path / "missing.txt"), "--output", str(tmp_path / "out.csv")]
    )
    assert rc_bad == 1


def test_final_partition_metadata_and_batch_vs_eval_equality_readonly() -> None:
    root = get_project_root()
    final_meta = json.loads((root / "models" / "final_model_metadata.json").read_text())
    assert final_meta["training_partition"]["n_engines"] == 100
    assert final_meta["training_partition"]["n_rows"] == 20631
    assert final_meta["feature_configuration"]["n_features"] == 181

    # Verify saved final_test_predictions matches batch_predictions & reloads identically
    eval_preds = pd.read_csv(root / "reports" / "final_test_predictions.csv")
    batch_preds = pd.read_csv(root / "reports" / "batch_predictions.csv")
    assert len(eval_preds) == 100
    assert eval_preds["engine_id"].tolist() == list(range(1, 101))
    assert np.allclose(eval_preds["predicted_rul"], batch_preds["predicted_rul"], atol=1e-12)

    # Verify RUL band metrics cover all 100 test engines
    band_df = compute_rul_band_metrics(
        eval_preds,
        bands=[
            {"label": "0-30", "min_rul": 0, "max_rul": 30},
            {"label": "31-60", "min_rul": 31, "max_rul": 60},
            {"label": "61-100", "min_rul": 61, "max_rul": 100},
            {"label": ">100", "min_rul": 101, "max_rul": None},
        ],
    )
    assert int(band_df["n_engines"].sum()) == 100

    # Verify final_model.joblib reloads and matches saved predictions
    final_pipe, meta = load_trusted_model(root / "models" / "final_model.joblib")
    test_input = load_inference_input(root / "data" / "raw" / "test_FD001.txt")
    live_preds = predict_last_cycle_rul(
        test_input,
        pipeline=final_pipe,
        model_version=str(meta["artifact_format_version"]),
    )
    assert np.allclose(live_preds["predicted_rul"], eval_preds["predicted_rul"], atol=1e-12)
