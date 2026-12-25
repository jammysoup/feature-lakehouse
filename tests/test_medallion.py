"""Integration tests for Bronze/Silver Delta Medallion, Quarantine, and SCD Type 2."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import polars as pl
import pytest

from feature_lakehouse.config import LakehouseSettings
from feature_lakehouse.simulator.generator import TelemetrySimulator
from feature_lakehouse.simulator.schemas import SimulationConfig
from feature_lakehouse.storage.contracts import DriftSeverity, SchemaDriftError
from feature_lakehouse.storage.delta import read_delta, table_history, table_version
from feature_lakehouse.storage.medallion import (
    BronzeIngestor,
    SilverTransformer,
    current_delta_versions,
)


@pytest.mark.integration
def test_bronze_idempotency_and_lossless_chaos_reconciliation(tmp_path: Path) -> None:
    """Bronze must be idempotent, and Silver + Quarantine must reconcile 100% of chaos faults."""
    settings = LakehouseSettings(data_dir=tmp_path)
    sim_cfg = SimulationConfig(
        num_tenants=45,
        num_days=20,
        start_date=date(2026, 1, 1),
        seed=42,
        profile="chaos",
        output_dir=settings.landing_dir,
        scale_events=0.45,
    )
    manifest = TelemetrySimulator(sim_cfg).run()

    ingestor = BronzeIngestor(settings)
    first_run = ingestor.run(schema_policy="allow_additive")
    assert not first_run.skipped
    assert len(first_run.feeds) == 5

    # Second run on identical landing batch must skip idempotently without bumping Delta version
    v_before = table_version(settings.bronze_dir / "telemetry_events")
    second_run = ingestor.run(schema_policy="allow_additive")
    assert second_run.skipped
    assert table_version(settings.bronze_dir / "telemetry_events") == v_before
    assert len(table_history(settings.bronze_dir / "telemetry_events")) == 1

    # Run Silver transformation
    silver_report = SilverTransformer(settings).run()

    # 100% lossless accounting: valid + quarantined == bronze input
    assert (
        silver_report.silver_telemetry_rows + silver_report.quarantined_rows
        == silver_report.bronze_telemetry_rows
    )
    assert silver_report.bronze_telemetry_rows == manifest.feeds["telemetry_events"].rows

    # Exact 1-to-1 fault catch rate against ground-truth simulator manifest
    faults = manifest.injected_faults
    assert (
        silver_report.quarantine_by_reason["duplicate_event_id"]
        == faults.duplicate_telemetry_events
    )
    assert silver_report.quarantine_by_reason["null_tenant_id"] == faults.null_tenant_ids
    assert silver_report.quarantine_by_reason["negative_duration_ms"] == faults.negative_durations
    assert silver_report.quarantine_by_reason["orphan_tenant_id"] == faults.orphan_tenant_ids

    # Silver telemetry must have strictly unique event_ids, no nulls, no negatives
    silver_tel = read_delta(settings.silver_dir / "telemetry_events")
    assert silver_tel.height == silver_report.silver_telemetry_rows
    assert silver_tel["event_id"].n_unique() == silver_tel.height
    assert silver_tel.filter(pl.col("tenant_id").is_null()).height == 0
    assert silver_tel.filter(pl.col("duration_ms") < 0).height == 0
    assert silver_report.late_arrival_rows > 0

    # Quarantine Delta table must carry structured failure taxonomy
    quarantine_df = read_delta(settings.silver_dir / "quarantine_telemetry")
    assert quarantine_df.height == silver_report.quarantined_rows
    assert "_failure_reasons" in quarantine_df.columns
    assert quarantine_df.filter(pl.col("_failure_reasons") == "").height == 0

    # Observability audit tables populated
    runs_df = read_delta(settings.observability_dir / "pipeline_runs")
    assert runs_df.height == 1
    versions = current_delta_versions(settings)
    assert "telemetry_events" in versions["bronze"]
    assert "dim_subscriptions_scd2" in versions["silver"]


@pytest.mark.integration
def test_scd2_subscription_invariants(tmp_path: Path) -> None:
    """SCD Type 2 table must maintain non-overlapping intervals and single current row/tenant."""
    settings = LakehouseSettings(data_dir=tmp_path)
    sim_cfg = SimulationConfig(
        num_tenants=60,
        num_days=35,
        start_date=date(2026, 1, 1),
        seed=9,
        profile="baseline",
        output_dir=settings.landing_dir,
        scale_events=0.25,
    )
    manifest = TelemetrySimulator(sim_cfg).run()
    BronzeIngestor(settings).run()
    SilverTransformer(settings).run()

    scd2 = read_delta(settings.silver_dir / "dim_subscriptions_scd2")
    # Every tenant has at least 1 row and some tenants have upgrades/downgrades/churns (> 1)
    assert scd2.height > manifest.num_tenants

    # Exactly 1 current row per tenant
    current_per_tenant = (
        scd2.group_by("tenant_id")
        .agg(pl.col("is_current").sum().alias("current_count"))
        .filter(pl.col("current_count") != 1)
    )
    assert current_per_tenant.height == 0

    # Every closed row has valid_from < valid_to and chains cleanly to the next version's valid_from
    chained = scd2.sort(["tenant_id", "version_num"]).with_columns(
        pl.col("valid_from").shift(-1).over("tenant_id").alias("next_valid_from")
    )
    closed = chained.filter(~pl.col("is_current"))
    assert closed.filter(pl.col("valid_to").is_null()).height == 0
    assert closed.filter(pl.col("valid_from") >= pl.col("valid_to")).height == 0
    assert closed.filter(pl.col("valid_to") != pl.col("next_valid_from")).height == 0


@pytest.mark.integration
def test_schema_evolution_strict_blocks_and_allow_additive_merges(tmp_path: Path) -> None:
    """Schema evolution profile fails under strict policy and merges under allow_additive."""
    settings = LakehouseSettings(data_dir=tmp_path)
    sim_cfg = SimulationConfig(
        num_tenants=25,
        num_days=16,
        start_date=date(2026, 1, 1),
        seed=55,
        profile="schema_evolution",
        output_dir=settings.landing_dir,
        scale_events=0.3,
    )
    TelemetrySimulator(sim_cfg).run()

    ingestor = BronzeIngestor(settings)
    with pytest.raises(SchemaDriftError, match="strict"):
        ingestor.run(schema_policy="strict")

    # Blocked attempt must still be audited in observability/schema_drift_log
    drift_log = read_delta(settings.observability_dir / "schema_drift_log")
    blocked_rows = drift_log.filter(pl.col("blocked"))
    assert blocked_rows.height == 1
    assert blocked_rows["table_name"][0] == "telemetry_events"

    # Allowing additive drift ingests cleanly and preserves evolved columns in Bronze Delta
    report = ingestor.run(schema_policy="allow_additive")
    tel_feed = next(f for f in report.feeds if f.feed == "telemetry_events")
    assert tel_feed.drift_severity == DriftSeverity.ADDITIVE
    assert set(tel_feed.added_columns) == {"edge_pop", "gpu_accelerated"}

    bronze_tel = read_delta(settings.bronze_dir / "telemetry_events")
    assert "edge_pop" in bronze_tel.columns
    assert "gpu_accelerated" in bronze_tel.columns
