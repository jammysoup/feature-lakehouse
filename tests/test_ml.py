"""Tests for embargoed temporal ML training, explainability, registry, and online scoring."""

from __future__ import annotations

import sqlite3
from datetime import date, timedelta
from pathlib import Path

import pytest

from feature_lakehouse.config import LakehouseSettings
from feature_lakehouse.features import (
    FeatureStoreBuilder,
    OnlineFeatureStore,
    feature_spec_hash,
)
from feature_lakehouse.ml import (
    ChurnScorer,
    ChurnTrainer,
    FeatureSpecMismatchError,
    ModelRegistry,
    ModelStatus,
    RiskTier,
    assign_risk_tier,
    temporal_embargo_split,
)
from feature_lakehouse.simulator.generator import TelemetrySimulator
from feature_lakehouse.simulator.schemas import SimulationConfig
from feature_lakehouse.storage.delta import read_delta
from feature_lakehouse.storage.medallion import BronzeIngestor, SilverTransformer


def _build_full_lakehouse(
    tmp_path: Path,
    *,
    num_tenants: int = 110,
    num_days: int = 55,
    seed: int = 9,
) -> LakehouseSettings:
    settings = LakehouseSettings(data_dir=tmp_path)
    TelemetrySimulator(
        SimulationConfig(
            num_tenants=num_tenants,
            num_days=num_days,
            start_date=date(2026, 1, 1),
            seed=seed,
            profile="baseline",
            output_dir=settings.landing_dir,
            scale_events=0.30,
        )
    ).run()
    BronzeIngestor(settings).run()
    SilverTransformer(settings).run()
    FeatureStoreBuilder(settings).build(warmup_days=7, horizon_days=14)
    OnlineFeatureStore(settings.online_db_path).materialize_from_gold(settings)
    return settings


def test_assign_risk_tier_boundaries() -> None:
    assert assign_risk_tier(0.85) == RiskTier.CRITICAL
    assert assign_risk_tier(0.50) == RiskTier.HIGH
    assert assign_risk_tier(0.25) == RiskTier.MEDIUM
    assert assign_risk_tier(0.05) == RiskTier.LOW


@pytest.mark.integration
def test_temporal_embargo_split_enforces_strict_chronology(tmp_path: Path) -> None:
    """Embargoed temporal split must guarantee train_end + embargo <= test_start."""
    settings = _build_full_lakehouse(tmp_path, num_tenants=60, num_days=45, seed=9)
    df = read_delta(settings.gold_dir / "training_dataset")

    train_df, test_df, applied_embargo = temporal_embargo_split(
        df, test_fraction=0.25, embargo_days=3
    )
    assert applied_embargo == 3
    train_max = train_df["as_of_date"].max()
    test_min = test_df["as_of_date"].min()
    assert isinstance(train_max, date) and isinstance(test_min, date)
    assert train_max + timedelta(days=3) <= test_min


@pytest.mark.integration
def test_train_champion_challenger_and_online_scoring(tmp_path: Path) -> None:
    """End-to-end training, Champion/Challenger promotion gate, explainability, and scoring."""
    settings = _build_full_lakehouse(tmp_path, num_tenants=110, num_days=55, seed=9)
    trainer = ChurnTrainer(settings)
    registry = ModelRegistry(settings)

    # 1. Initial model becomes Champion automatically
    card_v1 = trainer.train(seed=42, embargo_days=3)
    assert card_v1.status == ModelStatus.CHAMPION
    assert card_v1.promotion_reason == "initial_champion"
    assert card_v1.spec_hash == feature_spec_hash()
    assert card_v1.metrics.roc_auc > 0.65
    assert card_v1.metrics.pr_auc > 0.05
    assert 0.0 <= card_v1.metrics.brier_score <= 0.50
    assert len(card_v1.top_global_features) > 0
    assert "telemetry_events" in card_v1.silver_versions

    # 2. Challenger failing an unreachable promotion bar stays CHALLENGER
    card_v2 = trainer.train(seed=43, min_pr_auc_delta=0.99)
    assert card_v2.status == ModelStatus.CHALLENGER
    champ_now = registry.get_champion()
    assert champ_now is not None
    assert champ_now.model_id == card_v1.model_id

    # 3. Forced promotion promotes v3 to CHAMPION and archives v1
    card_v3 = trainer.train(seed=44, force_promote=True)
    assert card_v3.status == ModelStatus.CHAMPION
    assert card_v3.promotion_reason == "forced_promotion"
    all_models = {m.model_id: m for m in registry.list_models()}
    assert all_models[card_v1.model_id].status == ModelStatus.ARCHIVED
    assert all_models[card_v2.model_id].status == ModelStatus.CHALLENGER
    assert all_models[card_v3.model_id].status == ModelStatus.CHAMPION

    # 4. Online scoring with per-tenant reason codes & ARR ranking
    scorer = ChurnScorer(settings)
    active_ids = OnlineFeatureStore(settings.online_db_path).list_tenant_ids()
    pred = scorer.score_tenant(active_ids[0], top_k_reasons=5)
    assert pred.model_id == card_v3.model_id
    assert 0.0 <= pred.churn_probability <= 1.0
    assert len(pred.top_reasons) == 5
    assert pred.expected_arr_at_risk_usd >= 0.0
    assert pred.scoring_latency_ms >= 0.0

    ranked = scorer.rank_at_risk_tenants(limit=5)
    assert len(ranked) == 5
    arr_values = [p.expected_arr_at_risk_usd for p in ranked]
    assert arr_values == sorted(arr_values, reverse=True)


@pytest.mark.integration
def test_scorer_blocks_inference_on_spec_hash_mismatch(tmp_path: Path) -> None:
    """ChurnScorer must raise FeatureSpecMismatchError if online spec_hash drifts from model."""
    settings = _build_full_lakehouse(tmp_path, num_tenants=80, num_days=45, seed=9)
    ChurnTrainer(settings).train(seed=42)

    active_ids = OnlineFeatureStore(settings.online_db_path).list_tenant_ids()
    target_tid = active_ids[0]
    with sqlite3.connect(str(settings.online_db_path)) as conn:
        conn.execute(
            "UPDATE tenant_features SET spec_hash = ? WHERE tenant_id = ?",
            ("stale_spec_00000", target_tid),
        )

    scorer = ChurnScorer(settings)
    with pytest.raises(FeatureSpecMismatchError, match="spec_hash mismatch"):
        scorer.score_tenant(target_tid)
