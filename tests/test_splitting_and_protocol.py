"""Unit tests for engine-level splitting, GroupKFold, and validation cutoffs."""

from __future__ import annotations

import pandas as pd
import pytest

from src.splitting import (
    iter_group_kfold,
    split_train_val_by_engine,
    verify_disjoint_engine_groups,
)
from src.validation_protocol import (
    generate_multi_cutoff_schedule,
    generate_primary_validation_cutoffs,
    truncate_trajectories_at_cutoffs,
)


def _make_fleet_df(n_engines: int = 20, cycles_per_engine: int = 60) -> pd.DataFrame:
    rows = []
    for eid in range(1, n_engines + 1):
        for cyc in range(1, cycles_per_engine + 1):
            rows.append(
                {
                    "engine_id": eid,
                    "cycle": cyc,
                    "s2_T24": 640.0 + 0.05 * cyc + eid,
                    "s4_T50": 1400.0 + 0.2 * cyc,
                }
            )
    return pd.DataFrame(rows)


def test_engine_level_split_zero_overlap_and_reproducible() -> None:
    df = _make_fleet_df(n_engines=20, cycles_per_engine=10)
    split1 = split_train_val_by_engine(df, val_size=0.20, random_seed=42)
    split2 = split_train_val_by_engine(df, val_size=0.20, random_seed=42)

    assert len(split1.train_engine_ids) == 16
    assert len(split1.val_engine_ids) == 4
    assert split1.train_engine_ids == split2.train_engine_ids
    assert split1.val_engine_ids == split2.val_engine_ids
    assert set(split1.train_engine_ids).isdisjoint(set(split1.val_engine_ids))
    assert len(split1.train_df) + len(split1.val_df) == len(df)

    # Every engine retains all of its rows in its assigned partition
    for eid in split1.train_engine_ids:
        assert (split1.train_df["engine_id"] == eid).sum() == 10


def test_verify_disjoint_engine_groups_raises_on_leakage() -> None:
    df = _make_fleet_df(n_engines=4, cycles_per_engine=5)
    with pytest.raises(AssertionError, match="Data leakage detected"):
        verify_disjoint_engine_groups(df.iloc[:10], df.iloc[7:])


def test_group_kfold_engine_separation() -> None:
    df = _make_fleet_df(n_engines=15, cycles_per_engine=6)
    seen_val_engines: list[int] = []

    folds = list(iter_group_kfold(df, n_splits=5))
    assert len(folds) == 5

    for _, fit_idx, val_idx, fit_engines, val_engines in folds:
        assert set(fit_engines).isdisjoint(set(val_engines))
        assert len(fit_idx) + len(val_idx) == len(df)
        assert set(df.iloc[fit_idx]["engine_id"].unique()) == set(fit_engines)
        assert set(df.iloc[val_idx]["engine_id"].unique()) == set(val_engines)
        seen_val_engines.extend(val_engines)

    # Every engine appears in validation exactly once across the 5 folds
    assert sorted(seen_val_engines) == list(range(1, 16))


def test_validation_cutoff_protocol_truncation() -> None:
    val_df = _make_fleet_df(n_engines=5, cycles_per_engine=100)
    cutoffs = generate_primary_validation_cutoffs(val_df, seed=42, cap=125)
    assert len(cutoffs) == 5
    assert (cutoffs["cutoff_cycle"] >= 25).all()
    assert (cutoffs["RUL_raw"] == cutoffs["total_cycles"] - cutoffs["cutoff_cycle"]).all()

    truncated = truncate_trajectories_at_cutoffs(val_df, cutoffs)
    max_obs = truncated.groupby("engine_id")["cycle"].max().reset_index()
    merged = max_obs.merge(cutoffs, on="engine_id")
    assert (merged["cycle"] == merged["cutoff_cycle"]).all()

    multi = generate_multi_cutoff_schedule(val_df, fractions=(0.25, 0.5, 0.75))
    assert len(multi) == 15
