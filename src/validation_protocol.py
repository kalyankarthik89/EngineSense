"""Deterministic cutoff protocol for realistic endpoint validation on held-out engines."""

from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd


def generate_primary_validation_cutoffs(
    val_df: pd.DataFrame,
    seed: int = 42,
    min_cutoff_cycle: int = 25,
    min_remaining_cycles: int = 5,
    low_frac: float = 0.35,
    high_frac: float = 0.85,
    cap: int = 125,
) -> pd.DataFrame:
    """Sample one deterministic pre-failure cutoff cycle per held-out validation engine."""
    if not 0.0 < low_frac < high_frac < 1.0:
        raise ValueError("Cutoff fractions must satisfy 0 < low_frac < high_frac < 1.")

    rng = np.random.default_rng(seed)
    engine_lengths = (
        val_df.groupby("engine_id")["cycle"]
        .max()
        .sort_index()
    )

    records: list[dict[str, int]] = []
    for engine_id, total_cycles in engine_lengths.items():
        total = int(total_cycles)
        max_allowed = total - min_remaining_cycles
        min_allowed = min(min_cutoff_cycle, max_allowed)
        if max_allowed < 1:
            raise ValueError(
                f"Engine {engine_id} has length {total}, too short for min_remaining_cycles={min_remaining_cycles}."
            )
        frac = float(rng.uniform(low_frac, high_frac))
        cutoff = int(np.clip(round(frac * total), min_allowed, max_allowed))
        raw_rul = total - cutoff
        records.append(
            {
                "engine_id": int(engine_id),
                "cutoff_cycle": cutoff,
                "total_cycles": total,
                "RUL_raw": raw_rul,
                "RUL_capped": min(raw_rul, cap),
            }
        )

    return pd.DataFrame(records)


def generate_multi_cutoff_schedule(
    val_df: pd.DataFrame,
    fractions: Sequence[float] = (0.25, 0.50, 0.75, 0.90),
    cap: int = 125,
) -> pd.DataFrame:
    """Create secondary lifecycle-quantile cutoffs per validation engine."""
    engine_lengths = val_df.groupby("engine_id")["cycle"].max().sort_index()
    records: list[dict[str, object]] = []

    for engine_id, total_cycles in engine_lengths.items():
        total = int(total_cycles)
        for frac in fractions:
            if not 0.0 < frac < 1.0:
                raise ValueError(f"Fraction must be in (0, 1), got {frac}.")
            cutoff = int(np.clip(round(frac * total), 1, total - 1))
            raw_rul = total - cutoff
            records.append(
                {
                    "engine_id": int(engine_id),
                    "lifecycle_fraction": float(frac),
                    "cutoff_cycle": cutoff,
                    "total_cycles": total,
                    "RUL_raw": raw_rul,
                    "RUL_capped": min(raw_rul, cap),
                }
            )

    return pd.DataFrame(records)


def truncate_trajectories_at_cutoffs(
    df: pd.DataFrame,
    cutoffs_df: pd.DataFrame,
) -> pd.DataFrame:
    """Keep only observations up to and including each engine's cutoff cycle."""
    merged = df.merge(
        cutoffs_df[["engine_id", "cutoff_cycle"]],
        on="engine_id",
        how="inner",
        validate="many_to_one",
    )
    truncated = merged.loc[merged["cycle"] <= merged["cutoff_cycle"]].drop(
        columns=["cutoff_cycle"]
    )
    return truncated.sort_values(["engine_id", "cycle"]).reset_index(drop=True)
