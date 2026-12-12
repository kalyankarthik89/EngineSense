"""Unit tests for dataset loading, validation, and RUL target engineering."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.data_loader import load_fd001_datasets, load_rul_file, load_trajectory_file
from src.schema import ALL_COLUMNS
from src.targets import add_rul_targets, apply_rul_cap, compute_raw_rul
from src.validation import (
    DatasetValidationError,
    validate_rul_series,
    validate_trajectory_dataframe,
)


def _make_valid_df(n_engines: int = 2, cycles_per_engine: tuple[int, ...] = (5, 4)) -> pd.DataFrame:
    rows: list[list[float]] = []
    for eid_idx, n_cyc in enumerate(cycles_per_engine[:n_engines], start=1):
        for cyc in range(1, n_cyc + 1):
            settings = [0.001 * cyc, -0.0001 * cyc, 100.0]
            sensors = [float(eid_idx * 100 + cyc + s_idx) for s_idx in range(21)]
            rows.append([eid_idx, cyc, *settings, *sensors])
    df = pd.DataFrame(rows, columns=ALL_COLUMNS)
    df["engine_id"] = df["engine_id"].astype("int64")
    df["cycle"] = df["cycle"].astype("int64")
    return df


def _write_cmapss_txt(df: pd.DataFrame, path: Path) -> None:
    lines = []
    for row in df.itertuples(index=False):
        vals = [str(int(row[0])), str(int(row[1]))] + [str(v) for v in row[2:]]
        lines.append(" ".join(vals) + "  ")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_schema_loading_from_fixture(tmp_path: Path) -> None:
    df = _make_valid_df()
    txt_path = tmp_path / "sample_train.txt"
    _write_cmapss_txt(df, txt_path)

    loaded = load_trajectory_file(txt_path, dataset_name="sample")
    assert list(loaded.columns) == ALL_COLUMNS
    assert loaded.shape == (9, 26)
    assert loaded["engine_id"].dtype == np.int64
    assert loaded["cycle"].dtype == np.int64


def test_malformed_column_count_rejected(tmp_path: Path) -> None:
    bad_path = tmp_path / "bad_cols.txt"
    bad_path.write_text("1 1 0.0 0.0 100.0\n", encoding="utf-8")
    with pytest.raises(DatasetValidationError, match="Expected 26 columns"):
        load_trajectory_file(bad_path, dataset_name="bad")


def test_missing_and_non_finite_values_rejected() -> None:
    df_nan = _make_valid_df()
    df_nan.loc[2, "s2_T24"] = np.nan
    with pytest.raises(DatasetValidationError, match="missing"):
        validate_trajectory_dataframe(df_nan)

    df_inf = _make_valid_df()
    df_inf.loc[1, "s3_T30"] = np.inf
    with pytest.raises(DatasetValidationError, match="non-finite"):
        validate_trajectory_dataframe(df_inf)


def test_duplicate_engine_cycle_rejected() -> None:
    df = _make_valid_df(n_engines=1, cycles_per_engine=(4,))
    df.loc[2, "cycle"] = 2  # duplicates (engine_id=1, cycle=2)
    with pytest.raises(DatasetValidationError, match="duplicate"):
        validate_trajectory_dataframe(df)


def test_cycle_continuity_and_ordering_validation() -> None:
    df_gap = _make_valid_df(n_engines=1, cycles_per_engine=(4,))
    df_gap.loc[3, "cycle"] = 5  # gap: 1, 2, 3, 5
    with pytest.raises(DatasetValidationError, match="contiguous"):
        validate_trajectory_dataframe(df_gap)

    df_unordered = _make_valid_df(n_engines=1, cycles_per_engine=(4,))
    df_unordered.loc[[1, 2], "cycle"] = [3, 2]
    with pytest.raises(DatasetValidationError, match="strictly increasing"):
        validate_trajectory_dataframe(df_unordered)


def test_rul_alignment_and_non_negative_validation(tmp_path: Path) -> None:
    test_df = _make_valid_df(n_engines=2, cycles_per_engine=(3, 4))
    rul_path = tmp_path / "rul.txt"
    rul_path.write_text("10\n25\n", encoding="utf-8")
    rul_df = load_rul_file(rul_path, test_df=test_df, rul_col="true_rul")
    assert rul_df["engine_id"].tolist() == [1, 2]
    assert rul_df["true_rul"].tolist() == [10, 25]

    bad_rul = pd.DataFrame({"true_rul": [10, -1]})
    with pytest.raises(DatasetValidationError, match="negative"):
        validate_rul_series(bad_rul, test_df=test_df, rul_col="true_rul")

    wrong_len_rul = pd.DataFrame({"true_rul": [10]})
    with pytest.raises(DatasetValidationError, match="Row count"):
        validate_rul_series(wrong_len_rul, test_df=test_df, rul_col="true_rul")


def test_raw_and_capped_rul_calculation() -> None:
    df = _make_valid_df(n_engines=2, cycles_per_engine=(6, 3))
    out = add_rul_targets(df, cap=3)

    eng1_raw = out.loc[out["engine_id"] == 1, "RUL_raw"].tolist()
    eng1_cap = out.loc[out["engine_id"] == 1, "RUL_capped"].tolist()
    eng2_raw = out.loc[out["engine_id"] == 2, "RUL_raw"].tolist()

    assert eng1_raw == [5, 4, 3, 2, 1, 0]
    assert eng1_cap == [3, 3, 3, 2, 1, 0]
    assert eng2_raw == [2, 1, 0]

    with pytest.raises(ValueError):
        apply_rul_cap(compute_raw_rul(df), cap=0)


def test_official_fd001_loads_cleanly_readonly() -> None:
    train_df, test_df, rul_df = load_fd001_datasets(validate=True)
    assert train_df.shape == (20631, 26)
    assert test_df.shape == (13096, 26)
    assert rul_df.shape == (100, 2)
    assert train_df["engine_id"].nunique() == 100
    assert test_df["engine_id"].nunique() == 100
