"""Online churn risk scoring with runtime spec-hash verification and reason codes."""

from __future__ import annotations

import time

from feature_lakehouse.config import LakehouseSettings
from feature_lakehouse.features.online_store import OnlineFeatureRecord, OnlineFeatureStore
from feature_lakehouse.ml.explainer import explain_single_prediction
from feature_lakehouse.ml.registry import ModelBundle, ModelRegistry
from feature_lakehouse.ml.schemas import RiskTier, TenantRiskPrediction


class FeatureSpecMismatchError(RuntimeError):
    """Raised at inference time when online feature spec_hash disagrees with model spec_hash."""


def assign_risk_tier(probability: float) -> RiskTier:
    """Map calibrated churn probability to an actionable Customer Success risk tier."""
    if probability >= 0.70:
        return RiskTier.CRITICAL
    if probability >= 0.45:
        return RiskTier.HIGH
    if probability >= 0.20:
        return RiskTier.MEDIUM
    return RiskTier.LOW


class ChurnScorer:
    """Scores active tenants from OnlineFeatureStore using the registered Champion model."""

    def __init__(self, settings: LakehouseSettings, *, model_id: str | None = None) -> None:
        self.settings = settings
        self.registry = ModelRegistry(settings)
        self.online_store = OnlineFeatureStore(settings.online_db_path)
        self.bundle: ModelBundle = (
            self.registry.load_bundle(model_id)
            if model_id is not None
            else self.registry.load_champion_bundle()
        )

    def score_record(
        self,
        record: OnlineFeatureRecord,
        *,
        top_k_reasons: int = 5,
    ) -> TenantRiskPrediction:
        """Score a fetched OnlineFeatureRecord with runtime spec-hash verification."""
        if record.spec_hash != self.bundle.card.spec_hash:
            msg = (
                f"Feature spec_hash mismatch: model '{self.bundle.card.model_id}' "
                f"expects {self.bundle.card.spec_hash}, online store served {record.spec_hash}."
            )
            raise FeatureSpecMismatchError(msg)

        t0 = time.perf_counter()
        x_row = self.bundle.encoder.transform_dict(record.features)
        prob = float(self.bundle.model.predict_proba(x_row)[0, 1])
        reasons = explain_single_prediction(
            model=self.bundle.model,
            encoder=self.bundle.encoder,
            features=record.features,
            base_probability=prob,
            top_k=top_k_reasons,
        )
        scoring_ms = round((time.perf_counter() - t0) * 1000.0, 4)

        mrr = float(record.features.get("mrr_usd", 0.0))
        expected_arr_risk = round(mrr * 12.0 * prob, 2)

        return TenantRiskPrediction(
            tenant_id=record.tenant_id,
            as_of_date=record.as_of_date,
            model_id=self.bundle.card.model_id,
            spec_hash=record.spec_hash,
            churn_probability=round(prob, 4),
            risk_tier=assign_risk_tier(prob),
            mrr_usd=round(mrr, 2),
            expected_arr_at_risk_usd=expected_arr_risk,
            lookup_latency_ms=record.lookup_latency_ms,
            scoring_latency_ms=scoring_ms,
            top_reasons=reasons,
        )

    def score_tenant(self, tenant_id: str, *, top_k_reasons: int = 5) -> TenantRiskPrediction:
        """Fetch online features for ``tenant_id`` and return risk score + reason codes."""
        record = self.online_store.get_features(tenant_id)
        if record is None:
            msg = f"Tenant '{tenant_id}' not found in online feature store."
            raise KeyError(msg)
        return self.score_record(record, top_k_reasons=top_k_reasons)

    def rank_at_risk_tenants(
        self,
        *,
        limit: int = 10,
        top_k_reasons: int = 3,
    ) -> list[TenantRiskPrediction]:
        """Score all active online tenants and rank by expected ARR at risk descending."""
        tenant_ids = self.online_store.list_tenant_ids()
        records = self.online_store.get_features_batch(tenant_ids)
        predictions = [
            self.score_record(rec, top_k_reasons=top_k_reasons) for rec in records.values()
        ]
        predictions.sort(
            key=lambda p: (p.expected_arr_at_risk_usd, p.churn_probability),
            reverse=True,
        )
        return predictions[:limit]
