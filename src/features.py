"""Strictly causal time-series feature engineering for engine sensor trajectories."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
import pandas as pd

TARGET_COLUMN_NAMES = frozenset({"RUL", "RUL_raw", "RUL_capped", "true_rul"})


@dataclass(frozen=True)
class FeatureConfig:
    """Configuration controlling causal historical feature generation."""

    rolling_windows: tuple[int, ...] = (5, 10, 20)
    rolling_stats: tuple[str, ...] = ("mean", "std")
    lags: tuple[int, ...] = (1, 5)
    diffs: tuple[int, ...] = (1, 5)
    include_slope: bool = True
    slope_window: int = 10
    include_cycle: bool = True
    early_cycle_strategy: str = "causal_initial_clamp"


def _causal_rolling_slope_1d(values: np.ndarray, window: int) -> np.ndarray:
    """Compute causal OLS slope over trailing observations up to `window` cycles."""
    n = len(values)
    slopes = np.zeros(n, dtype=np.float64)
    if n < 2 or window < 2:
        return slopes

    for i in range(1, n):
        start = max(0, i - window + 1)
        y = values[start : i + 1]
        k = len(y)
        x_mean = 0.5 * (k - 1)
        # Sum of (x - x_mean)^2 for x = 0..k-1 is k*(k^2 - 1)/12
        denom = k * (k * k - 1) / 12.0
        if denom == 0.0:
            slopes[i] = 0.0
            continue
        x = np.arange(k, dtype=np.float64) - x_mean
        y_centered = y - y.mean()
        slopes[i] = float(np.dot(x, y_centered) / denom)
    return slopes


def build_causal_features(
    df: pd.DataFrame,
    sensor_cols: Sequence[str],
    config: FeatureConfig | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Generate leakage-free causal historical features grouped by engine_id.

    Returns:
        features_df: Predictor matrix aligned row-for-row with metadata_df.
        metadata_df: Copy of ['engine_id', 'cycle'] sorted identically to features_df.
    """
    cfg = config or FeatureConfig()
    if df.empty:
        raise ValueError("Input DataFrame cannot be empty.")
    if "engine_id" not in df.columns or "cycle" not in df.columns:
        raise ValueError("Input DataFrame must contain 'engine_id' and 'cycle' columns.")
    if not sensor_cols and not cfg.include_cycle:
        raise ValueError("At least one sensor column or include_cycle=True is required.")
    for col in sensor_cols:
        if col in TARGET_COLUMN_NAMES or col in ("engine_id", "cycle"):
            raise ValueError(f"Forbidden column '{col}' passed in sensor_cols.")
        if col not in df.columns:
            raise ValueError(f"Requested sensor column '{col}' missing from DataFrame.")

    if cfg.early_cycle_strategy != "causal_initial_clamp":
        raise ValueError(
            f"Unsupported early_cycle_strategy: {cfg.early_cycle_strategy}"
        )

    # Sort deterministically within each engine by ascending cycle while tracking original order
    work_df = df.copy()
    work_df["_orig_order"] = np.arange(len(work_df))
    sorted_df = work_df.sort_values(
        ["engine_id", "cycle"], kind="mergesort"
    ).reset_index(drop=True)
    metadata_df = sorted_df[["engine_id", "cycle"]].copy()

    sensor_list = list(sensor_cols)
    feature_blocks: list[pd.DataFrame] = []

    if cfg.include_cycle:
        feature_blocks.append(sorted_df[["cycle"]].astype(np.float64))

    if sensor_list:
        grouped = sorted_df.groupby("engine_id", sort=False)

        # A. Current sensor measurements
        current_df = sorted_df[sensor_list].astype(np.float64).copy()
        feature_blocks.append(current_df)

        # B. Causal trailing rolling statistics (never centered)
        for w in cfg.rolling_windows:
            if w < 1:
                raise ValueError(f"Rolling window must be >= 1, got {w}.")
            rolled = grouped[sensor_list].rolling(window=w, min_periods=1)
            if "mean" in cfg.rolling_stats:
                mean_df = rolled.mean().reset_index(level=0, drop=True)
                mean_df.columns = [f"{c}_roll_mean_{w}" for c in sensor_list]
                feature_blocks.append(mean_df)
            if "std" in cfg.rolling_stats:
                std_df = (
                    grouped[sensor_list]
                    .rolling(window=w, min_periods=2)
                    .std()
                    .reset_index(level=0, drop=True)
                    .fillna(0.0)
                )
                std_df.columns = [f"{c}_roll_std_{w}" for c in sensor_list]
                feature_blocks.append(std_df)

        # C & D. Causal lag and difference features (initial cycle clamped to cycle 1)
        initial_vals = grouped[sensor_list].transform("first").astype(np.float64)
        needed_shifts = sorted(set(cfg.lags).union(cfg.diffs))
        shifted_cache: dict[int, pd.DataFrame] = {}

        for k in needed_shifts:
            if k < 1:
                raise ValueError(f"Lag/diff step must be >= 1, got {k}.")
            lag_raw = grouped[sensor_list].shift(k)
            shifted_cache[k] = lag_raw.fillna(initial_vals).astype(np.float64)

        for k in cfg.lags:
            lag_df = shifted_cache[k].copy()
            lag_df.columns = [f"{c}_lag_{k}" for c in sensor_list]
            feature_blocks.append(lag_df)

        for k in cfg.diffs:
            diff_df = (current_df - shifted_cache[k]).astype(np.float64)
            diff_df.columns = [f"{c}_diff_{k}" for c in sensor_list]
            feature_blocks.append(diff_df)

        # E. Causal rolling OLS slope
        if cfg.include_slope:
            slope_w = cfg.slope_window
            slope_cols: dict[str, np.ndarray] = {}
            engine_slices = sorted_df.groupby("engine_id", sort=False).indices
            for col in sensor_list:
                arr = sorted_df[col].to_numpy(dtype=np.float64)
                out_col = np.zeros(len(sorted_df), dtype=np.float64)
                for idx_arr in engine_slices.values():
                    out_col[idx_arr] = _causal_rolling_slope_1d(arr[idx_arr], slope_w)
                slope_cols[f"{col}_roll_slope_{slope_w}"] = out_col
            feature_blocks.append(pd.DataFrame(slope_cols, index=sorted_df.index))

    features_df = pd.concat(feature_blocks, axis=1)
    inv_order = np.argsort(sorted_df["_orig_order"].to_numpy())
    features_df = features_df.iloc[inv_order].copy()
    metadata_df = metadata_df.iloc[inv_order].copy()
    features_df.index = df.index
    metadata_df.index = df.index
    return features_df, metadata_df
