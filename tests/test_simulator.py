"""Unit & integration tests for the deterministic telemetry simulator and DuckDB inspector."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import duckdb
import polars as pl
import pytest

from feature_lakehouse.inspector import inspect_telemetry_health, load_manifest
from feature_lakehouse.simulator.generator import TelemetrySimulator
from feature_lakehouse.simulator.schemas import SimulationConfig


@pytest.mark.integration
def test_simulation_is_deterministic(tmp_path: Path) -> None:
    """Two runs with the same seed must produce identical manifests and telemetry tables."""
    cfg_a = SimulationConfig(
        num_tenants=30,
        num_days=14,
        start_date=date(2026, 2, 1),
        seed=77,
        profile="baseline",
        output_dir=tmp_path / "run_a",
        scale_events=0.3,
    )
    cfg_b = cfg_a.model_copy(update={"output_dir": tmp_path / "run_b"})

    manifest_a = TelemetrySimulator(cfg_a).run()
    manifest_b = TelemetrySimulator(cfg_b).run()

    assert manifest_a == manifest_b

    df_a = pl.read_parquet(tmp_path / "run_a" / "telemetry_events" / "dt=*" / "*.parquet")
    df_b = pl.read_parquet(tmp_path / "run_b" / "telemetry_events" / "dt=*" / "*.parquet")
    assert df_a.equals(df_b)


@pytest.mark.integration
def test_chaos_fault_ledger_matches_duckdb_audit(tmp_path: Path) -> None:
    """Injected chaos faults must be detectable via DuckDB SQL and reconcile with manifest."""
    cfg = SimulationConfig(
        num_tenants=45,
        num_days=20,
        start_date=date(2026, 1, 1),
        seed=42,
        profile="chaos",
        output_dir=tmp_path / "landing",
        scale_events=0.5,
    )
    manifest = TelemetrySimulator(cfg).run()
    reloaded = load_manifest(cfg.output_dir)
    assert reloaded == manifest

    faults = manifest.injected_faults
    assert faults.total_faults > 0
    assert faults.duplicate_telemetry_events > 0
    assert faults.null_tenant_ids > 0
    assert faults.negative_durations > 0
    assert faults.orphan_tenant_ids > 0
    assert faults.late_arriving_events > 0

    health = inspect_telemetry_health(cfg.output_dir)
    assert health.total_rows == manifest.feeds["telemetry_events"].rows
    assert health.duplicate_rows == faults.duplicate_telemetry_events
    assert health.null_tenant_rows == faults.null_tenant_ids
    assert health.negative_duration_rows == faults.negative_durations
    assert health.orphan_tenant_rows == faults.orphan_tenant_ids
    assert health.late_arriving_rows == faults.late_arriving_events


@pytest.mark.integration
def test_drift_profile_shifts_latency_and_error_rate(tmp_path: Path) -> None:
    """Post-drift partitions must exhibit a clear latency and error-rate shift."""
    cfg = SimulationConfig(
        num_tenants=60,
        num_days=30,
        start_date=date(2026, 1, 1),
        seed=101,
        profile="drift",
        output_dir=tmp_path / "landing",
        scale_events=0.45,
    )
    manifest = TelemetrySimulator(cfg).run()
    assert manifest.drift_start_day is not None

    glob_path = (cfg.output_dir / "telemetry_events" / "dt=*" / "*.parquet").as_posix()
    con = duckdb.connect(database=":memory:")
    try:
        stats = con.execute(
            f"""
            WITH raw AS (
                SELECT
                    CAST(timezone('UTC', event_ts) AS DATE) AS event_dt,
                    duration_ms,
                    status_code
                FROM read_parquet('{glob_path}', hive_partitioning=true)
                WHERE duration_ms > 0
            )
            SELECT
                CASE
                    WHEN event_dt < DATE '2026-01-01' + INTERVAL '{manifest.drift_start_day} days'
                    THEN 'pre'
                    ELSE 'post'
                END AS regime,
                PERCENTILE_CONT(0.95) WITHIN GROUP (ORDER BY duration_ms) AS p95_ms,
                AVG(CASE WHEN status_code >= 400 THEN 1.0 ELSE 0.0 END) AS err_rate
            FROM raw
            GROUP BY 1
            """
        ).fetchall()
    finally:
        con.close()

    by_regime = {str(r[0]): (float(r[1]), float(r[2])) for r in stats}
    pre_p95, pre_err = by_regime["pre"]
    post_p95, post_err = by_regime["post"]

    assert post_p95 > pre_p95 * 1.4
    assert post_err > pre_err + 0.03


@pytest.mark.integration
def test_schema_evolution_adds_columns_and_remains_queryable(tmp_path: Path) -> None:
    """Schema evolution profile adds new telemetry columns mid-window cleanly."""
    cfg = SimulationConfig(
        num_tenants=30,
        num_days=20,
        start_date=date(2026, 1, 1),
        seed=55,
        profile="schema_evolution",
        output_dir=tmp_path / "landing",
        scale_events=0.35,
    )
    manifest = TelemetrySimulator(cfg).run()
    assert manifest.schema_evolution_day is not None

    early = pl.read_parquet(
        cfg.output_dir / "telemetry_events" / "dt=2026-01-01" / "part-000.parquet"
    )
    late = pl.read_parquet(
        cfg.output_dir / "telemetry_events" / "dt=2026-01-20" / "part-000.parquet"
    )

    assert "edge_pop" not in early.columns
    assert "gpu_accelerated" not in early.columns
    assert "edge_pop" in late.columns
    assert "gpu_accelerated" in late.columns

    # DuckDB inspector should read seamlessly across schema boundary via union_by_name
    health = inspect_telemetry_health(cfg.output_dir)
    assert health.total_rows == manifest.feeds["telemetry_events"].rows


@pytest.mark.integration
def test_churning_tenants_show_pre_churn_activity_decay(tmp_path: Path) -> None:
    """Churned tenants should show measurably lower telemetry right before churn."""
    cfg = SimulationConfig(
        num_tenants=120,
        num_days=45,
        start_date=date(2026, 1, 1),
        seed=9,
        profile="baseline",
        output_dir=tmp_path / "landing",
        scale_events=0.4,
    )
    manifest = TelemetrySimulator(cfg).run()
    assert manifest.churned_tenants >= 3

    subs_glob = (cfg.output_dir / "subscription_events" / "dt=*" / "*.parquet").as_posix()
    tel_glob = (cfg.output_dir / "telemetry_events" / "dt=*" / "*.parquet").as_posix()

    con = duckdb.connect(database=":memory:")
    try:
        res = con.execute(
            f"""
            WITH churns AS (
                SELECT tenant_id, CAST(timezone('UTC', event_ts) AS DATE) AS churn_dt
                FROM read_parquet('{subs_glob}', hive_partitioning=true)
                WHERE event_type = 'churned'
            ),
            daily AS (
                SELECT
                    t.tenant_id,
                    CAST(timezone('UTC', t.event_ts) AS DATE) AS event_dt,
                    COUNT(*) AS events
                FROM read_parquet('{tel_glob}', hive_partitioning=true) t
                INNER JOIN churns c ON t.tenant_id = c.tenant_id
                GROUP BY 1, 2
            ),
            labeled AS (
                SELECT
                    d.events,
                    CASE
                        WHEN d.event_dt BETWEEN c.churn_dt - INTERVAL '5 days'
                                            AND c.churn_dt - INTERVAL '1 day'
                        THEN 'final_5d'
                        WHEN d.event_dt <= DATE '2026-01-07'
                        THEN 'first_7d'
                    END AS phase
                FROM daily d
                INNER JOIN churns c ON d.tenant_id = c.tenant_id
            )
            SELECT phase, AVG(events)
            FROM labeled
            WHERE phase IS NOT NULL
            GROUP BY 1
            """
        ).fetchall()
    finally:
        con.close()

    by_phase = {str(r[0]): float(r[1]) for r in res}
    assert by_phase["final_5d"] < by_phase["first_7d"] * 0.75
