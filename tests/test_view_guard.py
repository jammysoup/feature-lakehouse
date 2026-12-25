"""Tests for AST-normalized SQL View Drift Guard and topological deployer."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import pytest

from feature_lakehouse.config import LakehouseSettings
from feature_lakehouse.drift.view_guard import (
    CyclicViewDependencyError,
    ViewStatus,
    build_local_view_guard,
    normalize_view_sql,
    resolve_deploy_order,
)
from feature_lakehouse.simulator.generator import TelemetrySimulator
from feature_lakehouse.simulator.schemas import SimulationConfig
from feature_lakehouse.storage.delta import read_delta
from feature_lakehouse.storage.medallion import BronzeIngestor, SilverTransformer

REPO_VIEWS_DIR = Path(__file__).resolve().parent.parent / "sql_views"


def test_ast_normalization_ignores_formatting_and_comments() -> None:
    sql_a = """
    -- Git formatted view
    SELECT
        tenant_id,
        COUNT(*) AS total_events
    FROM silver.telemetry_events
    WHERE duration_ms > 0
    GROUP BY tenant_id
    """
    sql_b = (
        "CREATE OR REPLACE VIEW serving.vw_test AS "
        "select tenant_id, count(*) as total_events "
        "from silver.telemetry_events where duration_ms > 0 group by tenant_id;"
    )
    _, hash_a = normalize_view_sql(sql_a, dialect="duckdb")
    _, hash_b = normalize_view_sql(sql_b, dialect="duckdb")
    assert hash_a == hash_b

    sql_drifted = (
        "SELECT tenant_id, COUNT(*) AS total_events "
        "FROM silver.telemetry_events WHERE duration_ms >= 500 GROUP BY tenant_id"
    )
    _, hash_drifted = normalize_view_sql(sql_drifted, dialect="duckdb")
    assert hash_drifted != hash_a


def test_topological_sort_and_cycle_detection() -> None:
    views = {
        "vw_top": "SELECT * FROM serving.vw_mid",
        "vw_mid": "SELECT * FROM serving.vw_base",
        "vw_base": "SELECT 1 AS id",
    }
    assert resolve_deploy_order(views) == ["vw_base", "vw_mid", "vw_top"]

    cyclic = {
        "vw_a": "SELECT * FROM serving.vw_b",
        "vw_b": "SELECT * FROM serving.vw_a",
    }
    with pytest.raises(CyclicViewDependencyError):
        resolve_deploy_order(cyclic)


@pytest.mark.integration
def test_view_guard_detects_missing_drifted_and_orphaned_views(tmp_path: Path) -> None:
    """Full lifecycle: MISSING -> deploy -> IN_SYNC -> manual edits -> DRIFTED & ORPHANED."""
    settings = LakehouseSettings(data_dir=tmp_path, sql_views_dir=REPO_VIEWS_DIR)
    TelemetrySimulator(
        SimulationConfig(
            num_tenants=25,
            num_days=14,
            start_date=date(2026, 1, 1),
            seed=19,
            profile="baseline",
            output_dir=settings.landing_dir,
            scale_events=0.3,
        )
    ).run()
    BronzeIngestor(settings).run()
    SilverTransformer(settings).run()

    adapter, guard = build_local_view_guard(settings)

    # 1. Before deployment: all 3 views are MISSING
    before = guard.audit()
    assert before.has_drift
    assert before.counts_by_status["missing"] == 3

    # 2. Deploy in topological order: vw_tenant_health_overview must come last
    order = guard.deploy()
    assert order[-1] == "vw_tenant_health_overview"
    assert set(order) == {
        "vw_tenant_current_subscriptions",
        "vw_tenant_daily_telemetry",
        "vw_tenant_health_overview",
    }
    assert adapter.query_view_count("vw_tenant_health_overview") == 25

    # 3. Immediately after deploy: 100% IN_SYNC
    synced = guard.audit()
    assert not synced.has_drift
    assert synced.counts_by_status["in_sync"] == 3

    # 4. Simulate manual portal drift: edit one view semantically & add an ad-hoc orphan view
    adapter.execute_raw(
        """
        CREATE OR REPLACE VIEW serving.vw_tenant_current_subscriptions AS
        SELECT tenant_id, plan_tier, mrr_usd
        FROM silver.dim_subscriptions_scd2
        WHERE is_current = TRUE AND mrr_usd > 1000
        """
    )
    adapter.execute_raw("CREATE OR REPLACE VIEW serving.vw_adhoc_portal_hack AS SELECT 1 AS x")

    drifted = guard.audit()
    assert drifted.has_drift
    by_name = {e.view_name: e for e in drifted.entries}
    assert by_name["vw_tenant_current_subscriptions"].status == ViewStatus.DRIFTED
    assert by_name["vw_tenant_current_subscriptions"].diff is not None
    assert by_name["vw_adhoc_portal_hack"].status == ViewStatus.ORPHANED
    assert by_name["vw_tenant_daily_telemetry"].status == ViewStatus.IN_SYNC

    # Audit history logged to observability Delta table
    audit_log = read_delta(settings.observability_dir / "view_drift_log")
    assert audit_log.height >= 9
