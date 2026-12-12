"""Model registry, builders, and end-to-end sklearn Pipeline factory."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from sklearn.base import BaseEstimator
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.pipeline import Pipeline

from src.features import FeatureConfig
from src.preprocessing import CausalPreprocessingPipeline


@dataclass(frozen=True)
class ModelSpec:
    """Declarative specification for a candidate regression model."""

    name: str
    family: str
    requires_scaling: bool
    feature_mode: str
    params: dict[str, Any]


def build_estimator(family: str, params: dict[str, Any]) -> BaseEstimator:
    """Instantiate a reproducible scikit-learn estimator by family name."""
    cfg = dict(params)
    if family == "dummy":
        return DummyRegressor(**cfg)
    if family == "cycle_only":
        return LinearRegression(**cfg)
    if family == "ridge":
        return Ridge(**cfg)
    if family == "random_forest":
        return RandomForestRegressor(**cfg)
    if family == "hist_gradient_boosting":
        return HistGradientBoostingRegressor(**cfg)
    raise ValueError(f"Unsupported model family: {family}")


def build_full_sklearn_pipeline(
    spec: ModelSpec,
    constant_std_tol: float = 1e-12,
    near_constant_nunique_tol: int | None = None,
    feature_config: FeatureConfig | None = None,
) -> Pipeline:
    """Construct a leakage-safe sklearn Pipeline combining preprocessing and regression."""
    preprocessor = CausalPreprocessingPipeline(
        constant_std_tol=constant_std_tol,
        near_constant_nunique_tol=near_constant_nunique_tol,
        feature_config=feature_config,
        feature_mode=spec.feature_mode,
        scale_features=spec.requires_scaling,
    )
    estimator = build_estimator(spec.family, spec.params)
    return Pipeline([("preprocessor", preprocessor), ("regressor", estimator)])


def load_model_candidates(model_cfg: dict[str, Any]) -> list[ModelSpec]:
    """Build ordered candidate list from model_config.yaml."""
    candidates: list[ModelSpec] = []

    for item in model_cfg.get("baselines", {}).get("dummy", []):
        candidates.append(
            ModelSpec(
                name=item["name"],
                family="dummy",
                requires_scaling=False,
                feature_mode="full_causal",
                params=dict(item.get("params", {})),
            )
        )
    for item in model_cfg.get("baselines", {}).get("cycle_only", []):
        candidates.append(
            ModelSpec(
                name=item["name"],
                family="cycle_only",
                requires_scaling=True,
                feature_mode="cycle_only",
                params=dict(item.get("params", {})),
            )
        )
    for item in model_cfg.get("ridge_candidates", []):
        candidates.append(
            ModelSpec(
                name=item["name"],
                family="ridge",
                requires_scaling=True,
                feature_mode="full_causal",
                params=dict(item.get("params", {})),
            )
        )
    for item in model_cfg.get("random_forest_candidates", []):
        candidates.append(
            ModelSpec(
                name=item["name"],
                family="random_forest",
                requires_scaling=False,
                feature_mode="full_causal",
                params=dict(item.get("params", {})),
            )
        )
    for item in model_cfg.get("hist_gb_candidates", []):
        candidates.append(
            ModelSpec(
                name=item["name"],
                family="hist_gradient_boosting",
                requires_scaling=False,
                feature_mode="full_causal",
                params=dict(item.get("params", {})),
            )
        )

    return candidates
