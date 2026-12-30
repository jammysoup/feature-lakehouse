"""Typed schemas for ML model cards, evaluation metrics, explainability, and scoring."""

from __future__ import annotations

from datetime import date, datetime
from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, Field

FeatureScalar = int | float | str


class ModelStatus(StrEnum):
    """Lifecycle status of a registered churn model."""

    CHAMPION = "champion"
    CHALLENGER = "challenger"
    ARCHIVED = "archived"


class RiskTier(StrEnum):
    """Actionable CSM intervention risk tier derived from churn probability."""

    CRITICAL = "critical"
    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"


class EvaluationMetrics(BaseModel):
    """Out-of-time holdout classification, calibration, and business-value metrics."""

    pr_auc: float
    roc_auc: float
    brier_score: float
    precision_at_10pct: float
    recall_at_10pct: float
    arr_at_risk_total_usd: float
    arr_at_risk_captured_top10pct_usd: float
    arr_capture_rate_top10pct: float


class FeatureReasonCode(BaseModel):
    """Per-tenant feature attribution relative to the healthy cohort baseline."""

    feature: str
    tenant_value: FeatureScalar
    cohort_baseline: FeatureScalar
    risk_delta: float
    direction: Literal["increases_risk", "decreases_risk", "neutral"]


class ModelCard(BaseModel):
    """Complete lineage, split metadata, metrics, and governance status for one trained model."""

    model_id: str
    trained_at: datetime
    algorithm: str = "HistGradientBoostingClassifier"
    seed: int
    status: ModelStatus
    promotion_reason: str
    spec_version: str
    spec_hash: str
    gold_training_version: int
    silver_versions: dict[str, int] = Field(default_factory=dict)
    train_rows: int
    test_rows: int
    train_positives: int
    test_positives: int
    train_start_date: date
    train_end_date: date
    test_start_date: date
    test_end_date: date
    embargo_days: int
    metrics: EvaluationMetrics
    top_global_features: list[tuple[str, float]] = Field(default_factory=list)
    artifact_dir: str


class TenantRiskPrediction(BaseModel):
    """Online churn prediction response with ARR-at-risk and per-tenant reason codes."""

    tenant_id: str
    as_of_date: date
    model_id: str
    spec_hash: str
    churn_probability: float
    risk_tier: RiskTier
    mrr_usd: float
    expected_arr_at_risk_usd: float
    lookup_latency_ms: float
    scoring_latency_ms: float
    top_reasons: list[FeatureReasonCode] = Field(default_factory=list)
