"""Leakage-safe, scikit-learn-compatible sensor selection and preprocessing."""

from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

from src.features import FeatureConfig, TARGET_COLUMN_NAMES, build_causal_features
from src.schema import SENSOR_COLUMNS


class TrainFittedSensorSelector(BaseEstimator, TransformerMixin):
    """Identify and drop constant (and optionally near-constant) sensors on train data only."""

    def __init__(
        self,
        candidate_sensors: Sequence[str] | None = None,
        constant_std_tol: float = 1e-12,
        near_constant_nunique_tol: int | None = None,
    ) -> None:
        self.candidate_sensors = candidate_sensors
        self.constant_std_tol = constant_std_tol
        self.near_constant_nunique_tol = near_constant_nunique_tol

    def fit(self, X: pd.DataFrame, y: pd.Series | None = None) -> "TrainFittedSensorSelector":
        candidates = (
            list(self.candidate_sensors)
            if self.candidate_sensors is not None
            else [c for c in SENSOR_COLUMNS if c in X.columns]
        )
        if not candidates:
            raise ValueError("No candidate sensor columns found in input DataFrame.")

        self.selected_sensors_: list[str] = []
        self.excluded_sensors_: dict[str, str] = {}

        for col in candidates:
            series = X[col]
            nunique = int(series.nunique(dropna=True))
            std_val = float(series.std(ddof=1)) if len(series) > 1 else 0.0

            if nunique <= 1 or std_val <= self.constant_std_tol:
                self.excluded_sensors_[col] = (
                    f"constant (nunique={nunique}, std={std_val:.3e})"
                )
            elif (
                self.near_constant_nunique_tol is not None
                and nunique <= self.near_constant_nunique_tol
            ):
                self.excluded_sensors_[col] = (
                    f"near-constant discrete (nunique={nunique} <= {self.near_constant_nunique_tol})"
                )
            else:
                self.selected_sensors_.append(col)

        if not self.selected_sensors_:
            raise ValueError("All candidate sensors were excluded during fit.")

        self.feature_names_in_ = np.asarray(candidates, dtype=object)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        if not hasattr(self, "selected_sensors_"):
            raise RuntimeError("TrainFittedSensorSelector must be fitted before transform.")
        missing = [c for c in self.selected_sensors_ if c not in X.columns]
        if missing:
            raise ValueError(f"Missing selected sensor columns at transform time: {missing}")

        keep_cols = [c for c in ("engine_id", "cycle") if c in X.columns] + self.selected_sensors_
        return X[keep_cols].copy()


class CausalPreprocessingPipeline(BaseEstimator, TransformerMixin):
    """End-to-end leakage-safe feature selector, causal feature builder, imputer, and optional scaler."""

    VALID_FEATURE_MODES = ("cycle_only", "current_sensors", "full_causal")

    def __init__(
        self,
        candidate_sensors: Sequence[str] | None = None,
        constant_std_tol: float = 1e-12,
        near_constant_nunique_tol: int | None = None,
        feature_config: FeatureConfig | None = None,
        feature_mode: str = "full_causal",
        scale_features: bool = True,
    ) -> None:
        self.candidate_sensors = candidate_sensors
        self.constant_std_tol = constant_std_tol
        self.near_constant_nunique_tol = near_constant_nunique_tol
        self.feature_config = feature_config
        self.feature_mode = feature_mode
        self.scale_features = scale_features

    def _strip_target_columns(self, df: pd.DataFrame) -> pd.DataFrame:
        drop_cols = [c for c in df.columns if c in TARGET_COLUMN_NAMES]
        return df.drop(columns=drop_cols) if drop_cols else df

    def _resolve_feature_config(self) -> FeatureConfig:
        if self.feature_mode not in self.VALID_FEATURE_MODES:
            raise ValueError(
                f"Invalid feature_mode '{self.feature_mode}'; expected one of {self.VALID_FEATURE_MODES}."
            )
        base = self.feature_config or FeatureConfig()
        if self.feature_mode == "cycle_only":
            return FeatureConfig(
                rolling_windows=(),
                rolling_stats=(),
                lags=(),
                diffs=(),
                include_slope=False,
                slope_window=base.slope_window,
                include_cycle=True,
                early_cycle_strategy=base.early_cycle_strategy,
            )
        if self.feature_mode == "current_sensors":
            return FeatureConfig(
                rolling_windows=(),
                rolling_stats=(),
                lags=(),
                diffs=(),
                include_slope=False,
                slope_window=base.slope_window,
                include_cycle=base.include_cycle,
                early_cycle_strategy=base.early_cycle_strategy,
            )
        return base

    def fit(
        self,
        X: pd.DataFrame,
        y: pd.Series | np.ndarray | None = None,
    ) -> "CausalPreprocessingPipeline":
        clean_df = self._strip_target_columns(X)
        self.feature_config_ = self._resolve_feature_config()

        if self.feature_mode == "cycle_only":
            self.selector_: TrainFittedSensorSelector | None = None
            self.selected_sensors_: list[str] = []
        else:
            self.selector_ = TrainFittedSensorSelector(
                candidate_sensors=self.candidate_sensors,
                constant_std_tol=self.constant_std_tol,
                near_constant_nunique_tol=self.near_constant_nunique_tol,
            ).fit(clean_df)
            self.selected_sensors_ = list(self.selector_.selected_sensors_)

        raw_features, _ = build_causal_features(
            clean_df,
            sensor_cols=self.selected_sensors_,
            config=self.feature_config_,
        )

        self.feature_names_out_ = list(raw_features.columns)
        self.imputer_ = SimpleImputer(strategy="median").fit(raw_features)
        imputed = self.imputer_.transform(raw_features)

        if self.scale_features:
            self.scaler_: StandardScaler | None = StandardScaler().fit(imputed)
        else:
            self.scaler_ = None

        return self

    def transform_with_metadata(
        self, X: pd.DataFrame
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Transform trajectories into ordered feature matrix and aligned metadata."""
        if not hasattr(self, "feature_names_out_"):
            raise RuntimeError("CausalPreprocessingPipeline must be fitted before transform.")

        clean_df = self._strip_target_columns(X)
        raw_features, metadata_df = build_causal_features(
            clean_df,
            sensor_cols=self.selected_sensors_,
            config=self.feature_config_,
        )

        # Enforce exact deterministic column order established at fit time
        ordered = raw_features[self.feature_names_out_]
        imputed = self.imputer_.transform(ordered)
        transformed = self.scaler_.transform(imputed) if self.scaler_ is not None else imputed

        features_df = pd.DataFrame(
            transformed,
            columns=self.feature_names_out_,
            index=ordered.index,
        )
        return features_df, metadata_df

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        features_df, _ = self.transform_with_metadata(X)
        return features_df

    def get_feature_names_out(self) -> list[str]:
        if not hasattr(self, "feature_names_out_"):
            raise RuntimeError("CausalPreprocessingPipeline must be fitted first.")
        return list(self.feature_names_out_)
