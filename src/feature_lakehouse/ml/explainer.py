"""Vectorized feature preprocessing and cohort-baseline per-tenant reason codes."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
import polars as pl

from feature_lakehouse.features.registry import FEATURE_DEFINITIONS, feature_columns
from feature_lakehouse.ml.schemas import FeatureReasonCode, FeatureScalar


@dataclass
class FeatureEncoder:
    """Deterministic zero-Pandas feature encoder for HistGradientBoostingClassifier.

    Preserves 1-to-1 positional correspondence with ``FEATURE_DEFINITIONS`` so
    per-tenant perturbation explainability runs in a single vectorized batch call.
    """

    feature_names: list[str]
    categorical_indices: list[int]
    category_maps: dict[str, dict[str, int]]
    healthy_baseline: dict[str, FeatureScalar]

    @classmethod
    def fit(
        cls, train_df: pl.DataFrame, *, label_col: str = "churn_within_horizon"
    ) -> FeatureEncoder:
        names = feature_columns()
        dtype_by_name = {f.name: f.dtype for f in FEATURE_DEFINITIONS}
        cat_indices: list[int] = []
        cat_maps: dict[str, dict[str, int]] = {}
        baseline: dict[str, FeatureScalar] = {}

        healthy_df = train_df.filter(pl.col(label_col) == 0)
        ref_df = healthy_df if healthy_df.height > 0 else train_df

        for idx, name in enumerate(names):
            if dtype_by_name[name] == "string":
                cat_indices.append(idx)
                unique_vals = sorted(str(v) for v in train_df[name].drop_nulls().unique().to_list())
                cat_maps[name] = {val: code for code, val in enumerate(unique_vals)}
                mode_series = ref_df[name].drop_nulls().mode()
                baseline[name] = (
                    str(mode_series[0])
                    if mode_series.len() > 0
                    else (unique_vals[0] if unique_vals else "unknown")
                )
            else:
                med = ref_df[name].cast(pl.Float64).median()
                med_val = float(med) if isinstance(med, (int, float)) else 0.0
                if dtype_by_name[name] == "int64":
                    baseline[name] = round(med_val)
                else:
                    baseline[name] = round(med_val, 6)

        return cls(
            feature_names=names,
            categorical_indices=cat_indices,
            category_maps=cat_maps,
            healthy_baseline=baseline,
        )

    def transform_dataframe(self, df: pl.DataFrame) -> np.ndarray[Any, np.dtype[np.float64]]:
        """Encode a Polars DataFrame into a ``(n_rows, n_features)`` float64 matrix."""
        cols: list[np.ndarray[Any, np.dtype[np.float64]]] = []
        for name in self.feature_names:
            if name in self.category_maps:
                mapping = self.category_maps[name]
                unknown_code = float(len(mapping))
                encoded = np.array(
                    [float(mapping.get(str(v), unknown_code)) for v in df[name].to_list()],
                    dtype=np.float64,
                )
                cols.append(encoded)
            else:
                arr = df[name].cast(pl.Float64).fill_null(0.0).to_numpy().astype(np.float64)
                cols.append(arr)
        return np.column_stack(cols)

    def transform_dict(
        self, features: dict[str, FeatureScalar]
    ) -> np.ndarray[Any, np.dtype[np.float64]]:
        """Encode one online feature dictionary into a ``(1, n_features)`` float64 array."""
        row = np.empty((1, len(self.feature_names)), dtype=np.float64)
        for idx, name in enumerate(self.feature_names):
            val = features.get(name, self.healthy_baseline[name])
            if name in self.category_maps:
                mapping = self.category_maps[name]
                row[0, idx] = float(mapping.get(str(val), len(mapping)))
            else:
                row[0, idx] = float(val) if val is not None else 0.0
        return row


def explain_single_prediction(
    *,
    model: Any,
    encoder: FeatureEncoder,
    features: dict[str, FeatureScalar],
    base_probability: float,
    top_k: int = 5,
) -> list[FeatureReasonCode]:
    """Compute exact perturbation risk deltas vs. the healthy cohort baseline.

    For each feature ``j``, replaces ``x[j]`` with ``healthy_baseline[j]`` and
    measures ``delta_j = P(churn | x) - P(churn | x with x_j = baseline_j)``.
    Positive ``risk_delta`` means the tenant's value pushes churn risk upward.
    """
    x_row = encoder.transform_dict(features)
    baseline_row = encoder.transform_dict(encoder.healthy_baseline)
    n_feat = len(encoder.feature_names)

    perturbed = np.repeat(x_row, n_feat, axis=0)
    for j in range(n_feat):
        perturbed[j, j] = baseline_row[0, j]

    perturbed_probs = model.predict_proba(perturbed)[:, 1]
    deltas = base_probability - perturbed_probs

    reasons: list[FeatureReasonCode] = []
    for j, name in enumerate(encoder.feature_names):
        delta = round(float(deltas[j]), 6)
        direction: Literal["increases_risk", "decreases_risk", "neutral"]
        if delta > 1e-5:
            direction = "increases_risk"
        elif delta < -1e-5:
            direction = "decreases_risk"
        else:
            direction = "neutral"
        reasons.append(
            FeatureReasonCode(
                feature=name,
                tenant_value=features.get(name, encoder.healthy_baseline[name]),
                cohort_baseline=encoder.healthy_baseline[name],
                risk_delta=delta,
                direction=direction,
            )
        )

    reasons.sort(key=lambda r: abs(r.risk_delta), reverse=True)
    return reasons[:top_k]


def compute_global_importance(
    *,
    model: Any,
    encoder: FeatureEncoder,
    x_eval: np.ndarray[Any, np.dtype[np.float64]],
    max_samples: int = 250,
    top_k: int = 10,
) -> list[tuple[str, float]]:
    """Compute mean absolute perturbation impact across a holdout sample."""
    if x_eval.shape[0] == 0:
        return []

    sample = x_eval[:max_samples]
    base_probs = model.predict_proba(sample)[:, 1]
    baseline_row = encoder.transform_dict(encoder.healthy_baseline)[0]

    scores: list[tuple[str, float]] = []
    for j, name in enumerate(encoder.feature_names):
        perturbed = sample.copy()
        perturbed[:, j] = baseline_row[j]
        delta_probs = np.abs(base_probs - model.predict_proba(perturbed)[:, 1])
        scores.append((name, round(float(np.mean(delta_probs)), 6)))

    scores.sort(key=lambda item: item[1], reverse=True)
    return scores[:top_k]
