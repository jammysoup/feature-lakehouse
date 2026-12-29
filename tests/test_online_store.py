"""Tests for SQLite WAL Online Feature Store and Offline/Online Parity Verification."""

from __future__ import annotations

import json
import sqlite3
from datetime import date
from pathlib import Path

import pytest

from feature_lakehouse.config import LakehouseSettings
from feature_lakehouse.features import (
    FeatureStoreBuilder,
    OnlineFeatureStore,
    feature_columns,
    feature_spec_hash,
    verify_offline_online_parity,
)
from feature_lakehouse.simulator.generator import TelemetrySimulator
from feature_lakehouse.simulator.schemas import SimulationConfig
from feature_lakehouse.storage.delta import read_delta
from feature_lakehouse.storage.medallion import BronzeIngestor, SilverTransformer


def _build_gold_env(
    tmp_path: Path, *, num_tenants: int = 35, num_days: int = 24
) -> LakehouseSettings:
    settings = LakehouseSettings(data_dir=tmp_path)
    TelemetrySimulator(
        SimulationConfig(
            num_tenants=num_tenants,
            num_days=num_days,
            start_date=date(2026, 1, 1),
            seed=42,
            profile="baseline",
            output_dir=settings.landing_dir,
            scale_events=0.35,
        )
    ).run()
    BronzeIngestor(settings).run()
    SilverTransformer(settings).run()
    FeatureStoreBuilder(settings).build(warmup_days=7, horizon_days=7)
    return settings


@pytest.mark.integration
def test_materialize_and_zero_skew_parity(tmp_path: Path) -> None:
    """Fresh materialization must pass offline/online parity with max_abs_diff == 0.0."""
    settings = _build_gold_env(tmp_path)
    store = OnlineFeatureStore(settings.online_db_path)

    assert not store.status().initialized

    mat = store.materialize_from_gold(settings)
    assert mat.tenants_synced > 0
    assert mat.feature_count == len(feature_columns())
    assert mat.spec_hash == feature_spec_hash()

    st = store.status()
    assert st.initialized
    assert st.spec_matches_registry
    assert st.tenant_count == mat.tenants_synced
    assert st.as_of_date == mat.as_of_date

    # Single and batch lookups return full feature dictionaries cleanly
    tenant_ids = store.list_tenant_ids()
    first = store.get_features(tenant_ids[0])
    assert first is not None
    assert len(first.features) == len(feature_columns())
    assert first.lookup_latency_ms >= 0.0
    assert store.get_features("ten_does_not_exist") is None

    batch = store.get_features_batch(tenant_ids[:5])
    assert set(batch.keys()) == set(tenant_ids[:5])
    assert store.get_features_batch([]) == {}

    # Strict < 1e-9 offline/online parity verification
    parity = verify_offline_online_parity(settings, tolerance=1e-9)
    assert parity.passed
    assert parity.spec_hash_match
    assert parity.tenants_checked == mat.tenants_synced
    assert parity.total_comparisons == mat.tenants_synced * len(feature_columns())
    assert parity.mismatch_count == 0
    assert parity.max_abs_diff == 0.0
    assert parity.missing_online_tenants == []
    assert parity.extra_online_tenants == []

    audit_log = read_delta(settings.observability_dir / "parity_audit_log")
    assert audit_log.height == 1
    assert bool(audit_log["passed"][0])


@pytest.mark.integration
def test_parity_catches_injected_float_and_categorical_skew(tmp_path: Path) -> None:
    """Parity gate must pinpoint exact feature discrepancies when online values drift."""
    settings = _build_gold_env(tmp_path, num_tenants=20, num_days=18)
    store = OnlineFeatureStore(settings.online_db_path)
    store.materialize_from_gold(settings)

    target_tid = store.list_tenant_ids()[0]
    rec = store.get_features(target_tid)
    assert rec is not None

    mutated = dict(rec.features)
    mutated["events_ratio_7d_vs_30d"] = float(mutated["events_ratio_7d_vs_30d"]) + 0.005
    mutated["plan_tier"] = "corrupted_tier"

    with sqlite3.connect(str(settings.online_db_path)) as conn:
        conn.execute(
            "UPDATE tenant_features SET features_json = ? WHERE tenant_id = ?",
            (json.dumps(mutated), target_tid),
        )

    parity = verify_offline_online_parity(settings, tolerance=1e-9)
    assert not parity.passed
    assert parity.mismatch_count == 2
    assert parity.max_abs_diff == pytest.approx(0.005, abs=1e-9)
    by_feat = {m.feature_name: m for m in parity.sample_mismatches}
    assert set(by_feat.keys()) == {"events_ratio_7d_vs_30d", "plan_tier"}
    assert by_feat["plan_tier"].online_value == "corrupted_tier"


@pytest.mark.integration
def test_parity_catches_missing_and_stale_extra_tenants(tmp_path: Path) -> None:
    """Parity gate must flag both missing active tenants and un-evicted stale tenants."""
    settings = _build_gold_env(tmp_path, num_tenants=20, num_days=18)
    store = OnlineFeatureStore(settings.online_db_path)
    store.materialize_from_gold(settings)

    tenant_ids = store.list_tenant_ids()
    dropped_tid = tenant_ids[0]
    template_tid = tenant_ids[1]

    with sqlite3.connect(str(settings.online_db_path)) as conn:
        row = conn.execute(
            "SELECT * FROM tenant_features WHERE tenant_id = ?", (template_tid,)
        ).fetchone()
        assert row is not None
        conn.execute("DELETE FROM tenant_features WHERE tenant_id = ?", (dropped_tid,))
        conn.execute(
            """
            INSERT INTO tenant_features (
                tenant_id, as_of_date, as_of_ts, spec_version, spec_hash,
                source_gold_version, materialized_at, features_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            ("ten_stale_churned", *row[1:]),
        )

    parity = verify_offline_online_parity(settings, tolerance=1e-9)
    assert not parity.passed
    assert parity.missing_online_tenants == [dropped_tid]
    assert parity.extra_online_tenants == ["ten_stale_churned"]

    # Re-materializing atomically heals both missing and stale rows
    store.materialize_from_gold(settings)
    healed = verify_offline_online_parity(settings, tolerance=1e-9)
    assert healed.passed
