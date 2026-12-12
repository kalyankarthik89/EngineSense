"""Regression and predictive-maintenance evaluation metrics for EngineSense."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    mean_absolute_error,
    median_absolute_error,
    r2_score,
    root_mean_squared_error,
)

MAX_SAFE_EXPONENT = 700.0


def clip_non_negative_predictions(y_pred: np.ndarray) -> np.ndarray:
    """Enforce physically valid non-negative RUL predictions (>= 0 cycles)."""
    arr = np.asarray(y_pred, dtype=np.float64)
    return np.maximum(arr, 0.0)


def compute_nasa_phm_score(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    max_exponent: float = MAX_SAFE_EXPONENT,
) -> tuple[float, float, int]:
    """Compute NASA PHM08 asymmetric exponential RUL score.

    Signed error: d = predicted_RUL - actual_RUL.
      - d < 0 (early prediction): exp(-d / 13) - 1
      - d >= 0 (late prediction): exp(d / 10) - 1

    Positive (late) errors are penalized more heavily than negative (early)
    errors of equal magnitude because late failure warnings carry higher operational risk.
    """
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    if yt.shape != yp.shape:
        raise ValueError(f"Shape mismatch: y_true {yt.shape} vs y_pred {yp.shape}.")
    if yt.size == 0:
        raise ValueError("Cannot compute NASA PHM score on empty arrays.")

    d = yp - yt
    exponents = np.where(d < 0.0, -d / 13.0, d / 10.0)
    n_clipped = int(np.sum(exponents > max_exponent))
    safe_exponents = np.clip(exponents, a_min=None, a_max=max_exponent)
    penalties = np.expm1(safe_exponents)
    total_score = float(np.sum(penalties))
    mean_score = float(np.mean(penalties))
    return total_score, mean_score, n_clipped


def compute_regression_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    clip_non_negative: bool = True,
) -> dict[str, float | int]:
    """Compute standard regression metrics and asymmetric predictive-maintenance scores."""
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    if yt.ndim != 1 or yp.ndim != 1 or yt.shape != yp.shape:
        raise ValueError(f"Expected matching 1D arrays, got {yt.shape} and {yp.shape}.")
    if yt.size == 0:
        raise ValueError("Cannot compute metrics on empty arrays.")
    if not (np.isfinite(yt).all() and np.isfinite(yp).all()):
        raise ValueError("Inputs to compute_regression_metrics must be finite.")

    if clip_non_negative:
        yp = clip_non_negative_predictions(yp)

    signed_error = yp - yt
    mae = float(mean_absolute_error(yt, yp))
    median_ae = float(median_absolute_error(yt, yp))
    rmse = float(root_mean_squared_error(yt, yp))
    r2 = float(r2_score(yt, yp)) if yt.size >= 2 else float("nan")
    nasa_total, nasa_mean, n_clipped = compute_nasa_phm_score(yt, yp)

    return {
        "n_samples": int(yt.size),
        "mae": mae,
        "median_ae": median_ae,
        "rmse": rmse,
        "r2": r2,
        "mean_signed_error": float(np.mean(signed_error)),
        "overestimation_rate": float(np.mean(signed_error > 0.0)),
        "underestimation_rate": float(np.mean(signed_error < 0.0)),
        "exact_rate": float(np.mean(signed_error == 0.0)),
        "nasa_score_total": nasa_total,
        "nasa_score_mean": nasa_mean,
        "nasa_overflow_clipped": n_clipped,
    }
