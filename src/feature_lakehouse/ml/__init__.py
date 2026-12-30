"""Temporal churn ML training, explainability, model registry, and online scoring."""

from feature_lakehouse.ml.explainer import (
    FeatureEncoder,
    compute_global_importance,
    explain_single_prediction,
)
from feature_lakehouse.ml.inference import (
    ChurnScorer,
    FeatureSpecMismatchError,
    assign_risk_tier,
)
from feature_lakehouse.ml.registry import ModelBundle, ModelRegistry
from feature_lakehouse.ml.schemas import (
    EvaluationMetrics,
    FeatureReasonCode,
    ModelCard,
    ModelStatus,
    RiskTier,
    TenantRiskPrediction,
)
from feature_lakehouse.ml.trainer import (
    ChurnTrainer,
    InsufficientTrainingDataError,
    evaluate_predictions,
    temporal_embargo_split,
)

__all__ = [
    "ChurnScorer",
    "ChurnTrainer",
    "EvaluationMetrics",
    "FeatureEncoder",
    "FeatureReasonCode",
    "FeatureSpecMismatchError",
    "InsufficientTrainingDataError",
    "ModelBundle",
    "ModelCard",
    "ModelRegistry",
    "ModelStatus",
    "RiskTier",
    "TenantRiskPrediction",
    "assign_risk_tier",
    "compute_global_importance",
    "evaluate_predictions",
    "explain_single_prediction",
    "temporal_embargo_split",
]
