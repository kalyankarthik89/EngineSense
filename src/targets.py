"""Remaining Useful Life (RUL) target calculation for run-to-failure trajectories."""

from __future__ import annotations

import pandas as pd


def compute_raw_rul(df: pd.DataFrame, target_col: str = "RUL_raw") -> pd.Series:
    """Compute raw RUL = max_cycle(engine_id) - cycle for complete trajectories."""
    if "engine_id" not in df.columns or "cycle" not in df.columns:
        raise ValueError("DataFrame must contain 'engine_id' and 'cycle' columns.")
    if df.empty:
        raise ValueError("Cannot compute RUL on an empty DataFrame.")

    max_cycles = df.groupby("engine_id")["cycle"].transform("max")
    raw_rul = (max_cycles - df["cycle"]).astype("int64")
    if (raw_rul < 0).any():
        raise ValueError("Computed negative raw RUL; check cycle values.")
    raw_rul.name = target_col
    return raw_rul


def apply_rul_cap(raw_rul: pd.Series, cap: int = 125, target_col: str = "RUL_capped") -> pd.Series:
    """Apply piecewise-linear upper cap to raw RUL values."""
    if cap <= 0:
        raise ValueError(f"RUL cap must be strictly positive, got {cap}.")
    if (raw_rul < 0).any():
        raise ValueError("raw_rul must be non-negative before capping.")
    capped = raw_rul.clip(upper=cap).astype("int64")
    capped.name = target_col
    return capped


def add_rul_targets(
    df: pd.DataFrame,
    cap: int | None = 125,
    raw_col: str = "RUL_raw",
    capped_col: str = "RUL_capped",
) -> pd.DataFrame:
    """Return a copy of df with raw RUL and optional piecewise-capped RUL columns."""
    out = df.copy()
    raw_rul = compute_raw_rul(out, target_col=raw_col)
    out[raw_col] = raw_rul
    if cap is not None:
        out[capped_col] = apply_rul_cap(raw_rul, cap=cap, target_col=capped_col)
    return out
