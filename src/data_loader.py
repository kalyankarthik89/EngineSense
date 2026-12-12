"""Modular, validated loading for NASA C-MAPSS FD001 text and RUL files."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.config import get_project_root
from src.schema import ALL_COLUMNS
from src.validation import (
    DatasetValidationError,
    validate_rul_series,
    validate_trajectory_dataframe,
)


def load_trajectory_file(
    file_path: str | Path,
    dataset_name: str = "trajectory",
    validate: bool = True,
) -> pd.DataFrame:
    """Load a whitespace-delimited C-MAPSS trajectory file with canonical schema."""
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"[{dataset_name}] File not found: {path}")
    if path.stat().st_size == 0:
        raise DatasetValidationError(f"[{dataset_name}] File is empty: {path}")

    try:
        raw = pd.read_csv(path, sep=r"\s+", header=None)
    except Exception as exc:
        raise DatasetValidationError(
            f"[{dataset_name}] Failed to parse whitespace-delimited file {path}: {exc}"
        ) from exc

    if raw.shape[1] != len(ALL_COLUMNS):
        raise DatasetValidationError(
            f"[{dataset_name}] Expected {len(ALL_COLUMNS)} columns in {path}, "
            f"found {raw.shape[1]}."
        )

    raw.columns = ALL_COLUMNS

    if validate:
        validate_trajectory_dataframe(raw, dataset_name=dataset_name)

    for col in ("engine_id", "cycle"):
        if np.all(np.equal(np.mod(raw[col].to_numpy(), 1), 0)):
            raw[col] = raw[col].astype("int64")

    return raw


def load_rul_file(
    file_path: str | Path,
    test_df: pd.DataFrame | None = None,
    rul_col: str = "RUL",
    validate: bool = True,
) -> pd.DataFrame:
    """Load an official C-MAPSS RUL label file and optionally validate test alignment."""
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"[RUL] File not found: {path}")
    if path.stat().st_size == 0:
        raise DatasetValidationError(f"[RUL] File is empty: {path}")

    try:
        rul_df = pd.read_csv(path, sep=r"\s+", header=None)
    except Exception as exc:
        raise DatasetValidationError(
            f"[RUL] Failed to parse RUL file {path}: {exc}"
        ) from exc

    if rul_df.shape[1] != 1:
        raise DatasetValidationError(
            f"[RUL] Expected 1 column in {path}, found {rul_df.shape[1]}."
        )

    rul_df.columns = [rul_col]

    if validate and test_df is not None:
        validate_rul_series(rul_df, test_df=test_df, rul_col=rul_col)

    if test_df is not None:
        rul_df = rul_df.copy()
        rul_df.insert(0, "engine_id", sorted(test_df["engine_id"].unique().tolist()))

    return rul_df


def load_fd001_datasets(
    raw_dir: str | Path | None = None,
    validate: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load official FD001 train, test, and RUL datasets separately without merging."""
    base_dir = Path(raw_dir) if raw_dir is not None else get_project_root() / "data" / "raw"
    train_df = load_trajectory_file(
        base_dir / "train_FD001.txt", dataset_name="train_FD001", validate=validate
    )
    test_df = load_trajectory_file(
        base_dir / "test_FD001.txt", dataset_name="test_FD001", validate=validate
    )
    rul_df = load_rul_file(
        base_dir / "RUL_FD001.txt", test_df=test_df, rul_col="true_rul", validate=validate
    )
    return train_df, test_df, rul_df
