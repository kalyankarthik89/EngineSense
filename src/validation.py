"""Automated data quality and schema validation for C-MAPSS datasets."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.schema import ALL_COLUMNS


class DatasetValidationError(ValueError):
    """Raised when an input C-MAPSS trajectory or RUL file fails integrity checks."""


def validate_trajectory_dataframe(
    df: pd.DataFrame,
    dataset_name: str = "trajectory",
    require_contiguous_cycles: bool = True,
) -> None:
    """Validate structure, types, finite values, keys, and cycle continuity."""
    if df.empty:
        raise DatasetValidationError(f"[{dataset_name}] DataFrame is empty.")

    expected_cols = list(ALL_COLUMNS)
    if list(df.columns) != expected_cols:
        raise DatasetValidationError(
            f"[{dataset_name}] Column mismatch: expected {len(expected_cols)} columns "
            f"{expected_cols}, got {len(df.columns)} columns {list(df.columns)}."
        )

    for col in df.columns:
        if pd.api.types.is_bool_dtype(df[col]) or not pd.api.types.is_numeric_dtype(df[col]):
            raise DatasetValidationError(
                f"[{dataset_name}] Column '{col}' must be numeric, got dtype {df[col].dtype}."
            )

    if df.isna().any().any():
        bad_cols = df.columns[df.isna().any()].tolist()
        raise DatasetValidationError(
            f"[{dataset_name}] Contains missing (NaN) values in columns: {bad_cols}."
        )

    values = df.to_numpy(dtype=np.float64)
    if not np.isfinite(values).all():
        raise DatasetValidationError(
            f"[{dataset_name}] Contains non-finite (inf / -inf) values."
        )

    for key_col in ("engine_id", "cycle"):
        if not np.all(np.equal(np.mod(df[key_col].to_numpy(), 1), 0)):
            raise DatasetValidationError(
                f"[{dataset_name}] Column '{key_col}' must contain integer values."
            )
        if (df[key_col] <= 0).any():
            raise DatasetValidationError(
                f"[{dataset_name}] Column '{key_col}' must be strictly positive (> 0)."
            )

    dup_mask = df.duplicated(subset=["engine_id", "cycle"])
    if dup_mask.any():
        n_dups = int(dup_mask.sum())
        raise DatasetValidationError(
            f"[{dataset_name}] Found {n_dups} duplicate (engine_id, cycle) rows."
        )

    for engine_id, grp in df.groupby("engine_id", sort=False):
        cycles = grp["cycle"].to_numpy()
        if not np.all(np.diff(cycles) > 0):
            raise DatasetValidationError(
                f"[{dataset_name}] Engine {engine_id} cycles are not strictly increasing."
            )
        if require_contiguous_cycles:
            if cycles[0] != 1 or not np.array_equal(cycles, np.arange(1, len(cycles) + 1)):
                raise DatasetValidationError(
                    f"[{dataset_name}] Engine {engine_id} cycles are not contiguous starting at 1."
                )


def validate_rul_series(
    rul_df: pd.DataFrame,
    test_df: pd.DataFrame,
    rul_col: str = "RUL",
) -> None:
    """Validate non-negative RUL labels and 1-to-1 alignment with test engine IDs."""
    if rul_df.empty:
        raise DatasetValidationError("[RUL] RUL DataFrame is empty.")

    if rul_col not in rul_df.columns or rul_df.shape[1] != 1:
        raise DatasetValidationError(
            f"[RUL] Expected exactly 1 column '{rul_col}', got {list(rul_df.columns)}."
        )

    series = rul_df[rul_col]
    if pd.api.types.is_bool_dtype(series) or not pd.api.types.is_numeric_dtype(series):
        raise DatasetValidationError(
            f"[RUL] Column '{rul_col}' must be numeric, got dtype {series.dtype}."
        )

    if series.isna().any() or not np.isfinite(series.to_numpy(dtype=np.float64)).all():
        raise DatasetValidationError("[RUL] Contains missing or non-finite values.")

    if (series < 0).any():
        raise DatasetValidationError("[RUL] Contains negative RUL values.")

    test_engine_ids = sorted(test_df["engine_id"].unique().tolist())
    if len(rul_df) != len(test_engine_ids):
        raise DatasetValidationError(
            f"[RUL] Row count ({len(rul_df)}) does not match unique test engines "
            f"({len(test_engine_ids)})."
        )

    expected_ids = list(range(1, len(test_engine_ids) + 1))
    if test_engine_ids != expected_ids:
        raise DatasetValidationError(
            f"[RUL] Test engine IDs must be contiguous 1..{len(test_engine_ids)} for "
            f"positional alignment with RUL labels."
        )
