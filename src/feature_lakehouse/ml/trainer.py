"""Embargoed temporal-split churn model trainer with ARR-at-risk evaluation."""

from __future__ import annotations

import json
from datetime import UTC, date, datetime, timedelta
from typing import Any
from uuid import uuid4

import numpy as np
import polars as pl
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

from feature_lakehouse.config import LakehouseSettings
from feature_lakehouse.features.registry import FEATURE_SPEC_VERSION, feature_spec_hash
from feature_lakehouse.ml.explainer import FeatureEncoder, compute_global_importance
from feature_lakehouse.ml.registry import ModelRegistry
from feature_lakehouse.ml.schemas import EvaluationMetrics, ModelCard, ModelStatus
from feature_lakehouse.storage.delta import read_delta, table_exists, table_version


class InsufficientTrainingDataError(ValueError):
    """Raised when the training dataset lacks enough dates or class balance to fit a model."""


def temporal_embargo_split(
    df: pl.DataFrame,
    *,
    test_fraction: float = 0.25,
    embargo_days: int = 3,
) -> tuple[pl.DataFrame, pl.DataFrame, int]:
    """Split a snapshot DataFrame strictly chronologically with an optional embargo gap.

    Guarantees ``max(train.as_of_date) < min(test.as_of_date)`` and drops dates in
    ``(test_start_date - embargo_days, test_start_date)`` when enough history exists
    so overlapping forward churn horizons do not bleed across the split boundary.
    """
    unique_dates = sorted(df["as_of_date"].unique().to_list())
    if len(unique_dates) < 3:
        msg = (
            f"Need at least 3 distinct snapshot dates for temporal split; got {len(unique_dates)}."
        )
        raise InsufficientTrainingDataError(msg)

    test_count = max(1, round(len(unique_dates) * test_fraction))
    test_start_idx = max(1, len(unique_dates) - test_count)
    test_start_date: date = unique_dates[test_start_idx]

    # Apply requested embargo gap if it preserves at least 2 training dates and positive labels
    applied_embargo = 0
    candidate_train_cutoff = test_start_date - timedelta(days=embargo_days)
    if embargo_days > 0:
        embargoed_train = df.filter(pl.col("as_of_date") <= candidate_train_cutoff)
        embargoed_dates = embargoed_train["as_of_date"].n_unique()
        embargoed_pos = int(embargoed_train["churn_within_horizon"].sum())
        if embargoed_dates >= 2 and embargoed_pos >= 1:
            train_df = embargoed_train
            applied_embargo = embargo_days
        else:
            train_df = df.filter(pl.col("as_of_date") < test_start_date)
    else:
        train_df = df.filter(pl.col("as_of_date") < test_start_date)

    test_df = df.filter(pl.col("as_of_date") >= test_start_date)
    return train_df, test_df, applied_embargo


def evaluate_predictions(
    *,
    y_true: np.ndarray[Any, np.dtype[np.int64]],
    y_prob: np.ndarray[Any, np.dtype[np.float64]],
    mrr_usd: np.ndarray[Any, np.dtype[np.float64]],
) -> EvaluationMetrics:
    """Compute imbalanced classification, calibration, and ARR-at-risk capture metrics."""
    has_both_classes = len(np.unique(y_true)) == 2
    pr_auc = float(average_precision_score(y_true, y_prob)) if has_both_classes else 0.0
    roc_auc = float(roc_auc_score(y_true, y_prob)) if has_both_classes else 0.5
    brier = float(brier_score_loss(y_true, y_prob))

    # Top-10% risk queue metrics (modeling realistic CSM outreach capacity)
    n = len(y_true)
    k = max(1, round(n * 0.10))
    top_idx = np.argsort(y_prob)[::-1][:k]
    top_y = y_true[top_idx]
    total_pos = int(np.sum(y_true))
    precision_10 = float(np.mean(top_y))
    recall_10 = float(np.sum(top_y) / total_pos) if total_pos > 0 else 0.0

    # Annualized recurring revenue (ARR = MRR * 12) at risk among true churners
    arr = mrr_usd * 12.0
    arr_total = float(np.sum(arr[y_true == 1]))
    arr_captured = float(np.sum(arr[top_idx][top_y == 1]))
    arr_rate = float(arr_captured / arr_total) if arr_total > 0.0 else 0.0

    return EvaluationMetrics(
        pr_auc=round(pr_auc, 4),
        roc_auc=round(roc_auc, 4),
        brier_score=round(brier, 4),
        precision_at_10pct=round(precision_10, 4),
        recall_at_10pct=round(recall_10, 4),
        arr_at_risk_total_usd=round(arr_total, 2),
        arr_at_risk_captured_top10pct_usd=round(arr_captured, 2),
        arr_capture_rate_top10pct=round(arr_rate, 4),
    )


class ChurnTrainer:
    """Trains, evaluates, explains, and registers churn models from Gold Delta tables."""

    def __init__(self, settings: LakehouseSettings) -> None:
        self.settings = settings
        self.registry = ModelRegistry(settings)

    def _latest_silver_versions(self) -> dict[str, int]:
        lineage_path = self.settings.gold_dir / "feature_lineage_registry"
        if not table_exists(lineage_path):
            return {}
        lineage_df = read_delta(lineage_path).sort("built_at", descending=True)
        if lineage_df.height == 0:
            return {}
        raw = json.loads(str(lineage_df["silver_versions_json"][0]))
        return {str(k): int(v) for k, v in raw.items()}

    def train(
        self,
        *,
        test_fraction: float = 0.25,
        embargo_days: int = 3,
        max_iter: int = 120,
        max_depth: int = 4,
        learning_rate: float = 0.06,
        seed: int = 42,
        min_pr_auc_delta: float = 0.0,
        force_promote: bool = False,
    ) -> ModelCard:
        """Fit a HistGradientBoostingClassifier with embargoed temporal holdout & governance."""
        train_path = self.settings.gold_dir / "training_dataset"
        if not table_exists(train_path):
            msg = "gold/training_dataset not found. Run `lakehouse features build` first."
            raise FileNotFoundError(msg)

        gold_ver = table_version(train_path)
        full_df = read_delta(train_path, version=gold_ver)
        if full_df.height < 20:
            msg = f"Training dataset too small ({full_df.height} rows)."
            raise InsufficientTrainingDataError(msg)

        train_df, test_df, applied_embargo = temporal_embargo_split(
            full_df,
            test_fraction=test_fraction,
            embargo_days=embargo_days,
        )

        y_train = train_df["churn_within_horizon"].to_numpy().astype(np.int64)
        y_test = test_df["churn_within_horizon"].to_numpy().astype(np.int64)
        if len(np.unique(y_train)) < 2:
            msg = (
                "Training split contains only one class; simulate more days/tenants or "
                "adjust horizon_days so positive churn labels appear in the training window."
            )
            raise InsufficientTrainingDataError(msg)

        encoder = FeatureEncoder.fit(train_df)
        x_train = encoder.transform_dataframe(train_df)
        x_test = encoder.transform_dataframe(test_df)

        clf = HistGradientBoostingClassifier(
            max_iter=max_iter,
            max_depth=max_depth,
            learning_rate=learning_rate,
            min_samples_leaf=max(5, min(15, train_df.height // 40)),
            l2_regularization=1.0,
            class_weight="balanced",
            categorical_features=encoder.categorical_indices,
            random_state=seed,
        )
        clf.fit(x_train, y_train)

        y_prob = clf.predict_proba(x_test)[:, 1].astype(np.float64)
        mrr_test = test_df["mrr_usd"].cast(pl.Float64).to_numpy().astype(np.float64)
        metrics = evaluate_predictions(y_true=y_test, y_prob=y_prob, mrr_usd=mrr_test)
        global_imp = compute_global_importance(model=clf, encoder=encoder, x_eval=x_test)

        train_min = train_df["as_of_date"].min()
        train_max = train_df["as_of_date"].max()
        test_min = test_df["as_of_date"].min()
        test_max = test_df["as_of_date"].max()
        assert isinstance(train_min, date) and isinstance(train_max, date)
        assert isinstance(test_min, date) and isinstance(test_max, date)

        model_id = f"churn_hgb_{datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')}_{uuid4().hex[:6]}"
        draft_card = ModelCard(
            model_id=model_id,
            trained_at=datetime.now(UTC),
            seed=seed,
            status=ModelStatus.CHALLENGER,
            promotion_reason="pending",
            spec_version=FEATURE_SPEC_VERSION,
            spec_hash=feature_spec_hash(),
            gold_training_version=gold_ver,
            silver_versions=self._latest_silver_versions(),
            train_rows=train_df.height,
            test_rows=test_df.height,
            train_positives=int(np.sum(y_train)),
            test_positives=int(np.sum(y_test)),
            train_start_date=train_min,
            train_end_date=train_max,
            test_start_date=test_min,
            test_end_date=test_max,
            embargo_days=applied_embargo,
            metrics=metrics,
            top_global_features=global_imp,
            artifact_dir="",
        )

        return self.registry.register(
            model=clf,
            encoder=encoder,
            card=draft_card,
            min_pr_auc_delta=min_pr_auc_delta,
            force_promote=force_promote,
        )
