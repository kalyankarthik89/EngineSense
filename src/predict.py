"""Reproducible inference pipeline, health categorization, and batch prediction CLI."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from src.config import get_project_root, load_config
from src.data_loader import load_trajectory_file
from src.metrics import clip_non_negative_predictions
from src.schema import ALL_COLUMNS
from src.validation import DatasetValidationError, validate_trajectory_dataframe

HEALTH_CATEGORY_DISCLAIMER = (
    "Demonstration prediction categories based solely on predicted RUL; "
    "not verified engineering health states or certified maintenance recommendations."
)


def classify_health_category(
    predicted_rul: float,
    critical_max_rul: float = 30.0,
    watch_max_rul: float = 60.0,
) -> str:
    """Assign an illustrative demonstration risk category from predicted RUL."""
    if critical_max_rul < 0 or watch_max_rul <= critical_max_rul:
        raise ValueError(
            f"Invalid thresholds: require 0 <= critical_max_rul ({critical_max_rul}) "
            f"< watch_max_rul ({watch_max_rul})."
        )
    if predicted_rul <= critical_max_rul:
        return "Critical"
    if predicted_rul <= watch_max_rul:
        return "Watch"
    return "Healthy"


def load_trusted_model(
    model_path: str | Path,
    trusted_dir: Path | None = None,
) -> tuple[Pipeline, dict[str, Any]]:
    """Load a locally trained Pipeline artifact strictly from a trusted directory."""
    root = get_project_root()
    allowed_dir = (trusted_dir or (root / "models")).resolve()

    resolved_model = Path(model_path)
    if not resolved_model.is_absolute():
        resolved_model = root / resolved_model
    resolved_model = resolved_model.resolve()

    if not resolved_model.exists() or not resolved_model.is_file():
        raise FileNotFoundError(f"Model artifact not found: {resolved_model}")

    try:
        resolved_model.relative_to(allowed_dir)
    except ValueError as exc:
        raise ValueError(
            f"Refusing to deserialize untrusted artifact outside {allowed_dir}: {resolved_model}"
        ) from exc

    if resolved_model.suffix != ".joblib":
        raise ValueError(f"Expected a .joblib model artifact, got {resolved_model.suffix}.")

    pipeline = joblib.load(resolved_model)
    if not isinstance(pipeline, Pipeline) or "preprocessor" not in pipeline.named_steps:
        raise ValueError(
            f"Loaded object from {resolved_model} is not a valid EngineSense sklearn Pipeline."
        )

    metadata: dict[str, Any] = {"artifact_format_version": "1.0.0"}
    meta_candidates = [
        resolved_model.with_name(f"{resolved_model.stem}_metadata.json"),
        resolved_model.with_name("model_metadata.json"),
    ]
    for meta_path in meta_candidates:
        if meta_path.exists():
            with meta_path.open("r", encoding="utf-8") as fh:
                metadata = json.load(fh)
            break

    return pipeline, metadata


def load_inference_input(input_path: str | Path) -> pd.DataFrame:
    """Load and strictly validate C-MAPSS .txt or documented-schema .csv sensor histories.

    Requires complete engine histories starting at cycle 1 with contiguous cycles,
    since causal rolling statistics and initial-value lag clamping depend on cycle 1.
    """
    path = Path(input_path)
    if not path.is_absolute():
        candidate = get_project_root() / path
        if candidate.exists():
            path = candidate

    if not path.exists():
        raise FileNotFoundError(f"Inference input file not found: {path}")
    if path.stat().st_size == 0:
        raise DatasetValidationError(f"Inference input file is empty: {path}")

    suffix = path.suffix.lower()
    if suffix == ".txt":
        return load_trajectory_file(path, dataset_name=path.name, validate=True)

    if suffix == ".csv":
        try:
            df = pd.read_csv(path)
        except Exception as exc:
            raise DatasetValidationError(f"Failed to parse CSV file {path}: {exc}") from exc

        forbidden = [c for c in df.columns if c in ("RUL", "RUL_raw", "RUL_capped", "true_rul")]
        if forbidden:
            raise DatasetValidationError(
                f"Inference input must not require or depend on target columns; found {forbidden}."
            )
        missing_cols = [c for c in ALL_COLUMNS if c not in df.columns]
        if missing_cols:
            raise DatasetValidationError(
                f"CSV file {path} missing required columns: {missing_cols}."
            )
        extra_cols = [c for c in df.columns if c not in ALL_COLUMNS]
        if extra_cols:
            raise DatasetValidationError(
                f"CSV file {path} contains unexpected columns: {extra_cols}."
            )

        ordered = df[ALL_COLUMNS].copy()
        validate_trajectory_dataframe(
            ordered, dataset_name=path.name, require_contiguous_cycles=True
        )
        ordered["engine_id"] = ordered["engine_id"].astype("int64")
        ordered["cycle"] = ordered["cycle"].astype("int64")
        return ordered

    raise ValueError(f"Unsupported input format '{suffix}'. Use .txt (C-MAPSS) or .csv.")


def predict_last_cycle_rul(
    df: pd.DataFrame,
    pipeline: Pipeline,
    model_version: str = "1.0.0",
    critical_max_rul: float = 30.0,
    watch_max_rul: float = 60.0,
    clip_non_negative: bool = True,
) -> pd.DataFrame:
    """Validate sensor histories and predict RUL at each engine's latest observed cycle."""
    if critical_max_rul < 0 or watch_max_rul <= critical_max_rul:
        raise ValueError("Health thresholds must satisfy 0 <= critical_max_rul < watch_max_rul.")

    # Validate strictly without requiring or touching RUL labels
    clean_cols = [c for c in ALL_COLUMNS if c in df.columns]
    if clean_cols != ALL_COLUMNS:
        raise DatasetValidationError(
            f"Input DataFrame must contain exact schema columns {ALL_COLUMNS}."
        )

    work_df = df[ALL_COLUMNS].copy().sort_values(["engine_id", "cycle"]).reset_index(drop=True)
    validate_trajectory_dataframe(
        work_df, dataset_name="inference_input", require_contiguous_cycles=True
    )

    preprocessor = pipeline.named_steps["preprocessor"]
    regressor = pipeline.named_steps["regressor"]

    X_feat, meta_df = preprocessor.transform_with_metadata(work_df)
    raw_preds = np.asarray(regressor.predict(X_feat), dtype=np.float64)
    if clip_non_negative:
        raw_preds = clip_non_negative_predictions(raw_preds)

    meta_work = meta_df.reset_index(drop=True).copy()
    meta_work["predicted_rul"] = raw_preds
    last_rows = (
        meta_work.sort_values(["engine_id", "cycle"])
        .groupby("engine_id", as_index=False)
        .tail(1)
        .sort_values("engine_id")
        .reset_index(drop=True)
    )

    categories = [
        classify_health_category(float(r), critical_max_rul, watch_max_rul)
        for r in last_rows["predicted_rul"]
    ]

    return pd.DataFrame(
        {
            "engine_id": last_rows["engine_id"].to_numpy(dtype=int),
            "latest_cycle": last_rows["cycle"].to_numpy(dtype=int),
            "predicted_rul": last_rows["predicted_rul"].to_numpy(dtype=float),
            "predicted_health_category": categories,
            "model_version": model_version,
        }
    )


def save_predictions(
    predictions_df: pd.DataFrame,
    output_path: str | Path,
    output_format: str | None = None,
    metadata: dict[str, Any] | None = None,
) -> Path:
    """Save structured predictions as CSV or JSON."""
    out = Path(output_path)
    if not out.is_absolute():
        out = get_project_root() / out
    out.parent.mkdir(parents=True, exist_ok=True)

    fmt = (output_format or out.suffix.lstrip(".")).lower()
    if fmt == "csv":
        predictions_df.to_csv(out, index=False)
        return out
    if fmt == "json":
        payload: dict[str, Any] = {
            "disclaimer": HEALTH_CATEGORY_DISCLAIMER,
            "n_engines": int(len(predictions_df)),
            **(metadata or {}),
            "predictions": predictions_df.to_dict(orient="records"),
        }
        with out.open("w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2)
        return out
    raise ValueError(f"Unsupported output format '{fmt}'; expected 'csv' or 'json'.")


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="EngineSense — Batch RUL Prediction CLI (Demonstration Prototype)"
    )
    parser.add_argument(
        "--input",
        required=True,
        help="Path to C-MAPSS whitespace .txt or documented 26-column .csv file.",
    )
    parser.add_argument(
        "--model",
        default="models/final_model.joblib",
        help="Path to trusted locally trained .joblib Pipeline under models/.",
    )
    parser.add_argument(
        "--output",
        required=True,
        help="Destination path for predictions (.csv or .json).",
    )
    parser.add_argument(
        "--format",
        choices=["csv", "json"],
        default=None,
        help="Optional explicit output format (overrides file extension).",
    )
    parser.add_argument(
        "--critical-max",
        type=float,
        default=None,
        help="Upper predicted RUL threshold for 'Critical' category (default from config).",
    )
    parser.add_argument(
        "--watch-max",
        type=float,
        default=None,
        help="Upper predicted RUL threshold for 'Watch' category (default from config).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    try:
        model_cfg = load_config(get_project_root() / "config" / "model_config.yaml")
        hc = model_cfg["health_categories"]
        crit_max = float(args.critical_max if args.critical_max is not None else hc["critical_max_rul"])
        watch_max = float(args.watch_max if args.watch_max is not None else hc["watch_max_rul"])

        t0 = time.perf_counter()
        pipeline, model_meta = load_trusted_model(args.model)
        input_df = load_inference_input(args.input)
        model_version = str(model_meta.get("artifact_format_version", "1.0.0"))
        preds_df = predict_last_cycle_rul(
            input_df,
            pipeline=pipeline,
            model_version=model_version,
            critical_max_rul=crit_max,
            watch_max_rul=watch_max,
            clip_non_negative=True,
        )
        runtime_sec = time.perf_counter() - t0

        out_path = save_predictions(
            preds_df,
            output_path=args.output,
            output_format=args.format,
            metadata={
                "model_name": model_meta.get("selected_experiment_name", "unknown"),
                "model_version": model_version,
                "n_input_rows": int(len(input_df)),
                "inference_runtime_sec": runtime_sec,
                "health_thresholds": {
                    "critical_max_rul": crit_max,
                    "watch_max_rul": watch_max,
                },
            },
        )
    except Exception as exc:
        print(f"[EngineSense Predict Error] {exc}", file=sys.stderr)
        return 1

    counts = preds_df["predicted_health_category"].value_counts().to_dict()
    print("=== EngineSense Batch Prediction Summary ===")
    print(f"Processed input records: {len(input_df):,} rows across {len(preds_df)} engines")
    print(f"Demonstration health categories: {counts}")
    print(f"Inference runtime: {runtime_sec:.4f}s")
    print(f"Saved predictions to: {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
