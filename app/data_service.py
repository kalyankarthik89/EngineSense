"""Cached artifact/report loading, upload validation, and historical replay services."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.pipeline import Pipeline

from src.config import get_project_root, load_config
from src.data_loader import load_rul_file, load_trajectory_file
from src.features import FeatureConfig, build_causal_features
from src.metrics import clip_non_negative_predictions
from src.predict import (
    classify_health_category,
    load_inference_input,
    load_trusted_model,
    predict_last_cycle_rul,
)
from src.schema import ALL_COLUMNS, SENSOR_COLUMNS
from src.validation import DatasetValidationError

DEFAULT_MAX_UPLOAD_BYTES = 10 * 1024 * 1024  # 10 MB
DEFAULT_MAX_UPLOAD_ROWS = 100_000


def get_app_configs(root: Path | None = None) -> tuple[dict[str, Any], dict[str, Any]]:
    """Load pipeline and model YAML configurations."""
    base = root or get_project_root()
    return (
        load_config(base / "config" / "pipeline_config.yaml"),
        load_config(base / "config" / "model_config.yaml"),
    )


@st.cache_resource(show_spinner=False)
def load_cached_final_model(
    model_rel_path: str = "models/final_model.joblib",
    root_str: str | None = None,
) -> tuple[Pipeline | None, dict[str, Any] | None, str | None]:
    """Load the trusted local final model artifact once per process (never retrains)."""
    root = Path(root_str) if root_str else get_project_root()
    try:
        pipe, meta = load_trusted_model(root / model_rel_path, trusted_dir=root / "models")
        return pipe, meta, None
    except Exception as exc:
        return None, None, str(exc)


@st.cache_data(show_spinner=False)
def load_csv_report(rel_path: str, root_str: str | None = None) -> tuple[pd.DataFrame | None, str | None]:
    """Load a report CSV safely with caching; return error string if missing/invalid."""
    root = Path(root_str) if root_str else get_project_root()
    path = root / rel_path
    if not path.exists():
        return None, f"Missing report file: {rel_path}"
    try:
        return pd.read_csv(path), None
    except Exception as exc:
        return None, f"Failed to read {rel_path}: {exc}"


@st.cache_data(show_spinner=False)
def load_json_report(rel_path: str, root_str: str | None = None) -> tuple[dict[str, Any] | None, str | None]:
    """Load a JSON report/metadata file safely with caching."""
    root = Path(root_str) if root_str else get_project_root()
    path = root / rel_path
    if not path.exists():
        return None, f"Missing JSON artifact: {rel_path}"
    try:
        with path.open("r", encoding="utf-8") as fh:
            return json.load(fh), None
    except Exception as exc:
        return None, f"Failed to read {rel_path}: {exc}"


@st.cache_data(show_spinner=False)
def load_official_test_dataset(
    root_str: str | None = None,
) -> tuple[pd.DataFrame | None, pd.DataFrame | None, str | None]:
    """Load official test trajectories and retrospective RUL labels (cached read-only)."""
    root = Path(root_str) if root_str else get_project_root()
    raw_dir = root / "data" / "raw"
    test_path = raw_dir / "test_FD001.txt"
    rul_path = raw_dir / "RUL_FD001.txt"
    if not test_path.exists():
        return None, None, "Official test trajectory file not found: data/raw/test_FD001.txt"
    try:
        test_df = load_trajectory_file(test_path, dataset_name="test_FD001", validate=True)
        rul_df = (
            load_rul_file(rul_path, test_df=test_df, rul_col="actual_rul", validate=True)
            if rul_path.exists()
            else None
        )
        return test_df, rul_df, None
    except Exception as exc:
        return None, None, f"Failed to load official test data: {exc}"


def apply_whatif_categories(
    df: pd.DataFrame,
    critical_max_rul: float,
    watch_max_rul: float,
) -> pd.DataFrame:
    """Recalculate demonstration risk categories only, leaving predicted_rul unchanged."""
    if critical_max_rul < 0 or watch_max_rul <= critical_max_rul:
        raise ValueError(
            "Thresholds must satisfy 0 <= Critical max < Watch max."
        )
    out = df.copy()
    out["predicted_health_category"] = [
        classify_health_category(float(v), critical_max_rul, watch_max_rul)
        for v in out["predicted_rul"]
    ]
    return out


def compute_fleet_kpis(
    preds_df: pd.DataFrame,
    total_sensor_records: int | None = None,
) -> dict[str, Any]:
    """Compute exact fleet KPI values directly from predictions DataFrame."""
    if preds_df.empty:
        return {
            "total_engines": 0,
            "total_records": int(total_sensor_records or 0),
            "healthy_count": 0,
            "watch_count": 0,
            "critical_count": 0,
            "mean_predicted_rul": 0.0,
            "median_predicted_rul": 0.0,
            "min_predicted_rul": 0.0,
        }
    counts = preds_df["predicted_health_category"].value_counts().to_dict()
    return {
        "total_engines": int(preds_df["engine_id"].nunique()),
        "total_records": int(total_sensor_records) if total_sensor_records is not None else int(preds_df["latest_cycle"].sum()),
        "healthy_count": int(counts.get("Healthy", 0)),
        "watch_count": int(counts.get("Watch", 0)),
        "critical_count": int(counts.get("Critical", 0)),
        "mean_predicted_rul": float(preds_df["predicted_rul"].mean()),
        "median_predicted_rul": float(preds_df["predicted_rul"].median()),
        "min_predicted_rul": float(preds_df["predicted_rul"].min()),
    }


def filter_fleet_dataframe(
    df: pd.DataFrame,
    engine_ids: list[int] | None = None,
    categories: list[str] | None = None,
    rul_range: tuple[float, float] | None = None,
) -> pd.DataFrame:
    """Filter fleet predictions by engine ID, category, and predicted RUL bounds."""
    mask = pd.Series(True, index=df.index)
    if engine_ids:
        mask &= df["engine_id"].isin(engine_ids)
    if categories:
        mask &= df["predicted_health_category"].isin(categories)
    if rul_range is not None:
        low, high = rul_range
        mask &= (df["predicted_rul"] >= float(low)) & (df["predicted_rul"] <= float(high))
    return df.loc[mask].copy().reset_index(drop=True)


def compute_historical_engine_replay(
    trajectories_df: pd.DataFrame,
    engine_id: int,
    max_cycle: int,
    pipeline: Pipeline,
    model_version: str = "1.0.0",
    critical_max_rul: float = 30.0,
    watch_max_rul: float = 60.0,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run strictly causal historical replay using ONLY cycles <= max_cycle.

    Returns:
        replay_trajectory_df: Cycles 1..max_cycle with causal predicted_rul per cycle.
        latest_summary_df: Single-row endpoint summary at cycle == max_cycle.
    """
    eng_df = trajectories_df[
        (trajectories_df["engine_id"] == int(engine_id))
        & (trajectories_df["cycle"] <= int(max_cycle))
    ].sort_values("cycle").reset_index(drop=True)

    if eng_df.empty:
        raise ValueError(f"No observations found for Engine {engine_id} up to cycle {max_cycle}.")

    preprocessor = pipeline.named_steps["preprocessor"]
    regressor = pipeline.named_steps["regressor"]

    X_feat, meta_df = preprocessor.transform_with_metadata(eng_df)
    preds = clip_non_negative_predictions(np.asarray(regressor.predict(X_feat), dtype=np.float64))

    replay_df = eng_df.copy()
    replay_df["predicted_rul"] = preds

    latest_summary_df = predict_last_cycle_rul(
        eng_df,
        pipeline=pipeline,
        model_version=model_version,
        critical_max_rul=critical_max_rul,
        watch_max_rul=watch_max_rul,
        clip_non_negative=True,
    )
    return replay_df, latest_summary_df


def compute_engine_sensor_features(
    trajectories_df: pd.DataFrame,
    engine_ids: list[int],
    sensor_col: str,
) -> pd.DataFrame:
    """Compute causal rolling, lag, diff, and slope features for selected engines & sensor."""
    if sensor_col not in SENSOR_COLUMNS:
        raise ValueError(f"Unknown sensor column: {sensor_col}")
    sub = trajectories_df[trajectories_df["engine_id"].isin(engine_ids)].copy()
    if sub.empty:
        raise ValueError("No records found for selected engine IDs.")

    cfg = FeatureConfig(
        rolling_windows=(5, 10, 20),
        rolling_stats=("mean", "std"),
        lags=(1, 5),
        diffs=(1, 5),
        include_slope=True,
        slope_window=10,
        include_cycle=False,
    )
    feats, meta = build_causal_features(sub, sensor_cols=[sensor_col], config=cfg)
    return pd.concat([meta.reset_index(drop=True), feats.reset_index(drop=True)], axis=1)


def parse_uploaded_sensor_file(
    file_bytes: bytes,
    filename: str,
    max_bytes: int = DEFAULT_MAX_UPLOAD_BYTES,
    max_rows: int = DEFAULT_MAX_UPLOAD_ROWS,
) -> pd.DataFrame:
    """Safely validate and parse an uploaded .txt or .csv sensor file without caching or execution."""
    if not filename:
        raise ValueError("Uploaded file must have a valid filename.")
    suffix = Path(filename).suffix.lower()
    if suffix not in (".txt", ".csv"):
        raise ValueError(
            f"Unsupported file type '{suffix}'. Only C-MAPSS .txt and documented-schema .csv files are accepted."
        )
    if len(file_bytes) == 0:
        raise DatasetValidationError("Uploaded file is empty.")
    if len(file_bytes) > max_bytes:
        raise ValueError(
            f"File exceeds size limit ({len(file_bytes):,} bytes > {max_bytes:,} bytes)."
        )

    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir) / f"upload{suffix}"
        tmp_path.write_bytes(file_bytes)
        df = load_inference_input(tmp_path)

    if len(df) > max_rows:
        raise ValueError(
            f"Uploaded dataset exceeds record limit ({len(df):,} rows > {max_rows:,} rows)."
        )
    return df


def build_example_csv_bytes(test_df: pd.DataFrame, engine_ids: tuple[int, ...] = (1, 3)) -> bytes:
    """Create a small valid 2-engine CSV example matching the documented 26-column schema."""
    sample = test_df[test_df["engine_id"].isin(engine_ids)][ALL_COLUMNS].copy()
    return sample.to_csv(index=False).encode("utf-8")
