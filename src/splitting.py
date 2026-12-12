"""Leakage-safe engine-level splitting and GroupKFold cross-validation."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterator

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold, GroupShuffleSplit


@dataclass(frozen=True)
class EngineSplitResult:
    """Container holding train/validation DataFrames and group metadata."""

    train_df: pd.DataFrame
    val_df: pd.DataFrame
    train_engine_ids: list[int]
    val_engine_ids: list[int]
    val_size: float
    random_seed: int


def verify_disjoint_engine_groups(
    df_a: pd.DataFrame,
    df_b: pd.DataFrame,
    name_a: str = "train",
    name_b: str = "validation",
) -> None:
    """Assert that two partitions share zero engine_id values and keep full trajectories."""
    engines_a = set(df_a["engine_id"].unique().tolist())
    engines_b = set(df_b["engine_id"].unique().tolist())
    overlap = engines_a.intersection(engines_b)
    if overlap:
        raise AssertionError(
            f"Data leakage detected: {name_a} and {name_b} share engine IDs {sorted(overlap)}."
        )


def split_train_val_by_engine(
    df: pd.DataFrame,
    val_size: float = 0.20,
    random_seed: int = 42,
) -> EngineSplitResult:
    """Split a trajectory DataFrame strictly by engine_id using GroupShuffleSplit."""
    if "engine_id" not in df.columns:
        raise ValueError("DataFrame must contain 'engine_id' column.")
    if not 0.0 < val_size < 1.0:
        raise ValueError(f"val_size must be in (0, 1), got {val_size}.")

    groups = df["engine_id"].to_numpy()
    splitter = GroupShuffleSplit(
        n_splits=1, test_size=val_size, random_state=random_seed
    )
    train_idx, val_idx = next(splitter.split(df, groups=groups))

    train_df = df.iloc[train_idx].copy().reset_index(drop=True)
    val_df = df.iloc[val_idx].copy().reset_index(drop=True)

    verify_disjoint_engine_groups(train_df, val_df, "train", "validation")

    train_ids = sorted(int(x) for x in train_df["engine_id"].unique())
    val_ids = sorted(int(x) for x in val_df["engine_id"].unique())

    if len(train_df) + len(val_df) != len(df):
        raise AssertionError("Row count mismatch after engine-level split.")

    return EngineSplitResult(
        train_df=train_df,
        val_df=val_df,
        train_engine_ids=train_ids,
        val_engine_ids=val_ids,
        val_size=val_size,
        random_seed=random_seed,
    )


def iter_group_kfold(
    df: pd.DataFrame,
    n_splits: int = 5,
) -> Iterator[tuple[int, np.ndarray, np.ndarray, list[int], list[int]]]:
    """Yield GroupKFold row indices and verified disjoint engine IDs per fold."""
    if "engine_id" not in df.columns:
        raise ValueError("DataFrame must contain 'engine_id' column.")
    n_engines = df["engine_id"].nunique()
    if n_splits < 2 or n_splits > n_engines:
        raise ValueError(
            f"n_splits={n_splits} invalid for dataset with {n_engines} unique engines."
        )

    groups = df["engine_id"].to_numpy()
    gkf = GroupKFold(n_splits=n_splits)

    for fold_idx, (fit_idx, val_idx) in enumerate(gkf.split(df, groups=groups)):
        fit_engines = sorted(int(x) for x in np.unique(groups[fit_idx]))
        val_engines = sorted(int(x) for x in np.unique(groups[val_idx]))
        if set(fit_engines).intersection(val_engines):
            raise AssertionError(
                f"GroupKFold fold {fold_idx} has overlapping engine IDs."
            )
        yield fold_idx, fit_idx, val_idx, fit_engines, val_engines


def save_split_metadata(
    split_result: EngineSplitResult,
    output_path: str | Path,
    n_cv_folds: int = 5,
) -> Path:
    """Persist deterministic split engine IDs and GroupKFold assignment metadata."""
    cv_folds: list[dict[str, object]] = []
    for fold_idx, _, _, fit_ids, fold_val_ids in iter_group_kfold(
        split_result.train_df, n_splits=n_cv_folds
    ):
        cv_folds.append(
            {
                "fold": fold_idx,
                "n_fit_engines": len(fit_ids),
                "n_val_engines": len(fold_val_ids),
                "fit_engine_ids": fit_ids,
                "val_engine_ids": fold_val_ids,
            }
        )

    payload = {
        "dataset": "NASA C-MAPSS FD001 (train_FD001 only; test_FD001 isolated)",
        "split_method": "GroupShuffleSplit",
        "val_size": split_result.val_size,
        "random_seed": split_result.random_seed,
        "n_train_engines": len(split_result.train_engine_ids),
        "n_val_engines": len(split_result.val_engine_ids),
        "n_train_rows": len(split_result.train_df),
        "n_val_rows": len(split_result.val_df),
        "train_engine_ids": split_result.train_engine_ids,
        "val_engine_ids": split_result.val_engine_ids,
        "cv_method": "GroupKFold",
        "n_cv_folds": n_cv_folds,
        "cv_folds_on_train": cv_folds,
    }

    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)
    return path


def load_split_metadata(metadata_path: str | Path) -> dict[str, object]:
    """Load persisted engine split and GroupKFold metadata from JSON."""
    path = Path(metadata_path)
    if not path.exists():
        raise FileNotFoundError(f"Split metadata file not found: {path}")
    with path.open("r", encoding="utf-8") as fh:
        payload = json.load(fh)
    if not isinstance(payload, dict) or "cv_folds_on_train" not in payload:
        raise ValueError(f"Malformed split metadata JSON at {path}.")
    return payload


def iter_saved_cv_folds(
    train_df: pd.DataFrame,
    metadata_path: str | Path,
) -> Iterator[tuple[int, pd.DataFrame, pd.DataFrame, list[int], list[int]]]:
    """Yield (fold_idx, fit_df, val_df, fit_ids, val_ids) from saved split metadata."""
    payload = load_split_metadata(metadata_path)
    expected_train = sorted(int(x) for x in payload["train_engine_ids"])
    actual_train = sorted(int(x) for x in train_df["engine_id"].unique())
    if actual_train != expected_train:
        raise ValueError(
            "train_df engine IDs do not match saved split_metadata.json train_engine_ids."
        )

    for fold_info in payload["cv_folds_on_train"]:
        fold_idx = int(fold_info["fold"])
        fit_ids = [int(x) for x in fold_info["fit_engine_ids"]]
        val_ids = [int(x) for x in fold_info["val_engine_ids"]]
        if set(fit_ids).intersection(val_ids):
            raise AssertionError(f"Saved fold {fold_idx} has overlapping engine IDs.")

        fit_df = train_df[train_df["engine_id"].isin(fit_ids)].copy().reset_index(drop=True)
        val_df = train_df[train_df["engine_id"].isin(val_ids)].copy().reset_index(drop=True)
        verify_disjoint_engine_groups(fit_df, val_df, f"fold_{fold_idx}_fit", f"fold_{fold_idx}_val")
        yield fold_idx, fit_df, val_df, fit_ids, val_ids
