"""DuckDB-powered inspection utilities for landing zone Parquet partitions."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import duckdb

from feature_lakehouse.simulator.schemas import SimulationManifest


@dataclass(frozen=True, slots=True)
class TelemetryHealthSnapshot:
    """Quick SQL-computed health indicators across landed telemetry partitions."""

    total_rows: int
    distinct_events: int
    duplicate_rows: int
    null_tenant_rows: int
    negative_duration_rows: int
    orphan_tenant_rows: int
    late_arriving_rows: int
    p50_duration_ms: float
    p95_duration_ms: float
    error_rate_pct: float


def load_manifest(landing_dir: Path) -> SimulationManifest:
    """Load and validate the simulation manifest from a landing directory."""
    manifest_path = landing_dir / "manifest.json"
    if not manifest_path.exists():
        msg = f"No manifest.json found in {landing_dir}. Run `lakehouse simulate` first."
        raise FileNotFoundError(msg)
    raw = json.loads(manifest_path.read_text(encoding="utf-8"))
    return SimulationManifest.model_validate(raw)


def inspect_telemetry_health(landing_dir: Path) -> TelemetryHealthSnapshot:
    """Run analytical DuckDB SQL over Hive-partitioned telemetry & tenant Parquet files.

    Uses ``union_by_name=true`` so partitions remain queryable even under the
    ``schema_evolution`` profile where new columns appear mid-window.
    """
    telemetry_glob = (landing_dir / "telemetry_events" / "dt=*" / "*.parquet").as_posix()
    tenants_file = (landing_dir / "tenants" / "tenants.parquet").as_posix()

    con = duckdb.connect(database=":memory:")
    try:
        con.execute(
            f"""
            CREATE VIEW telemetry AS
            SELECT *
            FROM read_parquet('{telemetry_glob}', hive_partitioning=true, union_by_name=true)
            """
        )
        con.execute(
            f"""
            CREATE VIEW tenants AS
            SELECT * FROM read_parquet('{tenants_file}')
            """
        )

        row = con.execute(
            """
            WITH base AS (
                SELECT
                    t.event_id,
                    t.tenant_id,
                    t.event_ts,
                    CAST(t.dt AS DATE) AS partition_dt,
                    t.duration_ms,
                    t.status_code,
                    d.tenant_id AS matched_tenant_id
                FROM telemetry t
                LEFT JOIN tenants d ON t.tenant_id = d.tenant_id
            )
            SELECT
                COUNT(*) AS total_rows,
                COUNT(DISTINCT event_id) AS distinct_events,
                COUNT(*) - COUNT(DISTINCT event_id) AS duplicate_rows,
                SUM(CASE WHEN tenant_id IS NULL THEN 1 ELSE 0 END) AS null_tenant_rows,
                SUM(CASE WHEN duration_ms < 0 THEN 1 ELSE 0 END) AS negative_duration_rows,
                SUM(
                    CASE
                        WHEN tenant_id IS NOT NULL AND matched_tenant_id IS NULL THEN 1
                        ELSE 0
                    END
                ) AS orphan_tenant_rows,
                SUM(
                    CASE
                        WHEN CAST(timezone('UTC', event_ts) AS DATE) < partition_dt THEN 1
                        ELSE 0
                    END
                ) AS late_arriving_rows,
                COALESCE(
                    PERCENTILE_CONT(0.50) WITHIN GROUP (ORDER BY duration_ms)
                        FILTER (WHERE duration_ms >= 0),
                    0.0
                ) AS p50_duration_ms,
                COALESCE(
                    PERCENTILE_CONT(0.95) WITHIN GROUP (ORDER BY duration_ms)
                        FILTER (WHERE duration_ms >= 0),
                    0.0
                ) AS p95_duration_ms,
                100.0 * AVG(CASE WHEN status_code >= 400 THEN 1.0 ELSE 0.0 END) AS error_rate_pct
            FROM base
            """
        ).fetchone()
    finally:
        con.close()

    assert row is not None
    return TelemetryHealthSnapshot(
        total_rows=int(row[0]),
        distinct_events=int(row[1]),
        duplicate_rows=int(row[2]),
        null_tenant_rows=int(row[3]),
        negative_duration_rows=int(row[4]),
        orphan_tenant_rows=int(row[5]),
        late_arriving_rows=int(row[6]),
        p50_duration_ms=round(float(row[7]), 1),
        p95_duration_ms=round(float(row[8]), 1),
        error_rate_pct=round(float(row[9]), 2),
    )
