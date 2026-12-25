"""Bronze and Silver Medallion pipelines with Quarantine routing, SCD2, and audit telemetry."""

from __future__ import annotations

import hashlib
import json
import time
from datetime import UTC, date, datetime
from pathlib import Path
from uuid import uuid4

import polars as pl
from pydantic import BaseModel, Field

from feature_lakehouse.config import LakehouseSettings
from feature_lakehouse.storage.contracts import (
    BRONZE_CONTRACTS,
    DriftSeverity,
    SchemaDriftReport,
    SchemaPolicy,
    classify_schema_drift,
    enforce_schema_policy,
)
from feature_lakehouse.storage.delta import read_delta, table_exists, table_version, write_delta

LANDING_FEEDS: tuple[str, ...] = (
    "tenants",
    "subscription_events",
    "telemetry_events",
    "support_tickets",
    "invoices",
)


class FeedIngestionResult(BaseModel):
    """Per-feed outcome of a Bronze ingestion run."""

    feed: str
    rows_ingested: int
    delta_version: int
    drift_severity: DriftSeverity
    added_columns: list[str] = Field(default_factory=list)


class BronzeRunReport(BaseModel):
    """Summary emitted by BronzeIngestor.run()."""

    batch_id: str
    batch_fingerprint: str
    skipped: bool = False
    schema_policy: SchemaPolicy
    duration_ms: int
    feeds: list[FeedIngestionResult] = Field(default_factory=list)


class SilverRunReport(BaseModel):
    """Summary emitted by SilverTransformer.run() with lossless reconciliation counts."""

    run_id: str
    duration_ms: int
    bronze_telemetry_rows: int
    silver_telemetry_rows: int
    quarantined_rows: int
    late_arrival_rows: int
    quarantine_by_reason: dict[str, int] = Field(default_factory=dict)
    silver_tenants_rows: int
    scd2_rows: int
    scd2_current_rows: int
    silver_tickets_rows: int
    silver_invoices_rows: int
    delta_versions: dict[str, int] = Field(default_factory=dict)


def _compute_manifest_fingerprint(landing_dir: Path) -> str:
    manifest_path = landing_dir / "manifest.json"
    if not manifest_path.exists():
        msg = f"No manifest.json found in {landing_dir}. Run `lakehouse simulate` first."
        raise FileNotFoundError(msg)
    return hashlib.sha256(manifest_path.read_bytes()).hexdigest()[:16]


def _read_landing_feed(landing_dir: Path, feed: str) -> pl.DataFrame:
    """Read a landing feed (partitioned or single-file) with diagonal schema union."""
    feed_dir = landing_dir / feed
    if not feed_dir.exists():
        msg = f"Expected landing feed directory missing: {feed_dir}"
        raise FileNotFoundError(msg)

    part_files = sorted(feed_dir.glob("dt=*/*.parquet"))
    if part_files:
        frames: list[pl.DataFrame] = []
        for parquet_path in part_files:
            dt_str = parquet_path.parent.name.removeprefix("dt=")
            source_dt = date.fromisoformat(dt_str)
            part_df = pl.read_parquet(parquet_path).with_columns(
                pl.lit(source_dt).cast(pl.Date).alias("_source_dt")
            )
            frames.append(part_df)
        return pl.concat(frames, how="diagonal_relaxed")

    flat_files = sorted(feed_dir.glob("*.parquet"))
    if not flat_files:
        msg = f"No Parquet files found under {feed_dir}"
        raise FileNotFoundError(msg)
    return pl.concat(
        [
            pl.read_parquet(p).with_columns(pl.lit(None, dtype=pl.Date).alias("_source_dt"))
            for p in flat_files
        ],
        how="diagonal_relaxed",
    )


class BronzeIngestor:
    """Idempotent Bronze Delta Lake ingestor with schema-drift classification & audit logging."""

    def __init__(self, settings: LakehouseSettings) -> None:
        self.settings = settings

    @property
    def _audit_table_path(self) -> Path:
        return self.settings.observability_dir / "ingestion_audit"

    @property
    def _drift_log_path(self) -> Path:
        return self.settings.observability_dir / "schema_drift_log"

    def _is_batch_ingested(self, fingerprint: str) -> bool:
        if not table_exists(self._audit_table_path):
            return False
        audit_df = read_delta(self._audit_table_path)
        return bool(audit_df.filter(pl.col("batch_fingerprint") == fingerprint).height > 0)

    def _log_schema_drift(
        self,
        batch_id: str,
        report: SchemaDriftReport,
        policy: SchemaPolicy,
        blocked: bool,
    ) -> None:
        row = pl.DataFrame(
            [
                {
                    "checked_at": datetime.now(UTC),
                    "batch_id": batch_id,
                    "table_name": report.table_name,
                    "contract_version": report.contract_version,
                    "severity": report.severity.value,
                    "policy": policy,
                    "blocked": blocked,
                    "missing_columns_json": json.dumps(report.missing_columns),
                    "added_columns_json": json.dumps(report.added_columns),
                    "type_changes_json": json.dumps(
                        [tc.model_dump() for tc in report.type_changes]
                    ),
                }
            ]
        )
        write_delta(row, self._drift_log_path, mode="append")

    def run(
        self,
        *,
        schema_policy: SchemaPolicy = "allow_additive",
        force: bool = False,
    ) -> BronzeRunReport:
        """Ingest all 5 landing feeds into append-only Bronze Delta tables."""
        t0 = time.perf_counter()
        fingerprint = _compute_manifest_fingerprint(self.settings.landing_dir)
        batch_id = f"batch_{datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')}_{uuid4().hex[:6]}"

        if not force and self._is_batch_ingested(fingerprint):
            elapsed = int((time.perf_counter() - t0) * 1000)
            return BronzeRunReport(
                batch_id=batch_id,
                batch_fingerprint=fingerprint,
                skipped=True,
                schema_policy=schema_policy,
                duration_ms=elapsed,
                feeds=[],
            )

        ingested_at = datetime.now(UTC)
        results: list[FeedIngestionResult] = []

        # Validate all feeds before writing so a strict schema failure stays clean
        staged: list[tuple[str, pl.DataFrame, SchemaDriftReport]] = []
        for feed in LANDING_FEEDS:
            df = _read_landing_feed(self.settings.landing_dir, feed)
            contract = BRONZE_CONTRACTS[feed]
            drift_report = classify_schema_drift(df, contract, ignore_columns={"_source_dt"})

            will_block = drift_report.severity == DriftSeverity.BREAKING or (
                schema_policy == "strict" and drift_report.severity == DriftSeverity.ADDITIVE
            )
            self._log_schema_drift(batch_id, drift_report, schema_policy, blocked=will_block)
            enforce_schema_policy(drift_report, schema_policy)
            staged.append((feed, df, drift_report))

        for feed, df, drift_report in staged:
            enriched = df.with_columns(
                pl.lit(batch_id).alias("_batch_id"),
                pl.lit(fingerprint).alias("_batch_fingerprint"),
                pl.lit(ingested_at).alias("_ingested_at"),
            )
            target_path = self.settings.bronze_dir / feed
            version = write_delta(
                enriched,
                target_path,
                mode="append",
                schema_mode="merge" if schema_policy == "allow_additive" else None,
            )
            results.append(
                FeedIngestionResult(
                    feed=feed,
                    rows_ingested=enriched.height,
                    delta_version=version,
                    drift_severity=drift_report.severity,
                    added_columns=drift_report.added_columns,
                )
            )

        audit_row = pl.DataFrame(
            [
                {
                    "batch_id": batch_id,
                    "batch_fingerprint": fingerprint,
                    "ingested_at": ingested_at,
                    "schema_policy": schema_policy,
                    "total_rows": sum(r.rows_ingested for r in results),
                }
            ]
        )
        write_delta(audit_row, self._audit_table_path, mode="append")

        elapsed = int((time.perf_counter() - t0) * 1000)
        return BronzeRunReport(
            batch_id=batch_id,
            batch_fingerprint=fingerprint,
            skipped=False,
            schema_policy=schema_policy,
            duration_ms=elapsed,
            feeds=results,
        )


class SilverTransformer:
    """Transforms Bronze Delta tables into clean Silver tables, Quarantine, and SCD Type 2."""

    def __init__(self, settings: LakehouseSettings) -> None:
        self.settings = settings

    @property
    def _runs_audit_path(self) -> Path:
        return self.settings.observability_dir / "pipeline_runs"

    def run(self) -> SilverRunReport:
        """Execute Silver cleaning, quarantine routing, SCD Type 2 build, and audit logging."""
        t0 = time.perf_counter()
        run_id = f"silver_{datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')}_{uuid4().hex[:6]}"
        executed_at = datetime.now(UTC)

        bronze_tenants = read_delta(self.settings.bronze_dir / "tenants")
        bronze_subs = read_delta(self.settings.bronze_dir / "subscription_events")
        bronze_tel = read_delta(self.settings.bronze_dir / "telemetry_events")
        bronze_tickets = read_delta(self.settings.bronze_dir / "support_tickets")
        bronze_invoices = read_delta(self.settings.bronze_dir / "invoices")

        # 1. Silver Tenants (deduplicated dimension)
        silver_tenants = (
            bronze_tenants.sort("_ingested_at", descending=True)
            .unique(subset=["tenant_id"], keep="first")
            .with_columns(
                pl.col("tenant_id").str.strip_chars(),
                pl.col("org_name").str.strip_chars(),
                pl.col("industry_segment").str.strip_chars().str.to_lowercase(),
                pl.col("region").str.strip_chars().str.to_lowercase(),
            )
            .sort("tenant_id")
        )
        valid_tenant_ids = silver_tenants.select("tenant_id")

        # 2. Silver Telemetry + Lossless Quarantine Routing
        silver_tel, quarantine_tel, reason_counts = self._clean_and_quarantine_telemetry(
            bronze_tel=bronze_tel,
            valid_tenant_ids=valid_tenant_ids,
            quarantined_at=executed_at,
        )

        # 3. SCD Type 2 Subscription History
        scd2_df = self._build_subscriptions_scd2(bronze_subs)

        # 4. Silver Support Tickets & Invoices
        silver_tickets = self._clean_tickets(bronze_tickets, valid_tenant_ids)
        silver_invoices = self._clean_invoices(bronze_invoices, valid_tenant_ids)

        # Write all Silver Delta tables
        versions: dict[str, int] = {
            "tenants": write_delta(
                silver_tenants,
                self.settings.silver_dir / "tenants",
                mode="overwrite",
                schema_mode="overwrite",
            ),
            "telemetry_events": write_delta(
                silver_tel,
                self.settings.silver_dir / "telemetry_events",
                mode="overwrite",
                schema_mode="overwrite",
            ),
            "quarantine_telemetry": write_delta(
                quarantine_tel,
                self.settings.silver_dir / "quarantine_telemetry",
                mode="overwrite",
                schema_mode="overwrite",
            ),
            "dim_subscriptions_scd2": write_delta(
                scd2_df,
                self.settings.silver_dir / "dim_subscriptions_scd2",
                mode="overwrite",
                schema_mode="overwrite",
            ),
            "support_tickets": write_delta(
                silver_tickets,
                self.settings.silver_dir / "support_tickets",
                mode="overwrite",
                schema_mode="overwrite",
            ),
            "invoices": write_delta(
                silver_invoices,
                self.settings.silver_dir / "invoices",
                mode="overwrite",
                schema_mode="overwrite",
            ),
        }

        late_count = int(silver_tel.filter(pl.col("is_late_arrival")).height)
        scd2_current = int(scd2_df.filter(pl.col("is_current")).height)
        elapsed = int((time.perf_counter() - t0) * 1000)

        # Log operational run telemetry for historical observability
        run_row = pl.DataFrame(
            [
                {
                    "run_id": run_id,
                    "stage": "silver_transform",
                    "executed_at": executed_at,
                    "duration_ms": elapsed,
                    "bronze_telemetry_rows": bronze_tel.height,
                    "silver_telemetry_rows": silver_tel.height,
                    "quarantined_rows": quarantine_tel.height,
                    "late_arrival_rows": late_count,
                    "scd2_rows": scd2_df.height,
                    "silver_telemetry_version": versions["telemetry_events"],
                    "scd2_version": versions["dim_subscriptions_scd2"],
                }
            ]
        )
        write_delta(run_row, self._runs_audit_path, mode="append")

        return SilverRunReport(
            run_id=run_id,
            duration_ms=elapsed,
            bronze_telemetry_rows=bronze_tel.height,
            silver_telemetry_rows=silver_tel.height,
            quarantined_rows=quarantine_tel.height,
            late_arrival_rows=late_count,
            quarantine_by_reason=reason_counts,
            silver_tenants_rows=silver_tenants.height,
            scd2_rows=scd2_df.height,
            scd2_current_rows=scd2_current,
            silver_tickets_rows=silver_tickets.height,
            silver_invoices_rows=silver_invoices.height,
            delta_versions=versions,
        )

    @staticmethod
    def _clean_and_quarantine_telemetry(
        *,
        bronze_tel: pl.DataFrame,
        valid_tenant_ids: pl.DataFrame,
        quarantined_at: datetime,
    ) -> tuple[pl.DataFrame, pl.DataFrame, dict[str, int]]:
        """Validate every telemetry row, routing invalid records losslessly to quarantine."""
        known_tenants = valid_tenant_ids.with_columns(pl.lit(True).alias("_tenant_exists"))

        # Preserve ingestion order within each event_id so the first record stays primary
        # and every subsequent copy is flagged as duplicate_event_id.
        staged = (
            bronze_tel.with_row_index("_row_idx")
            .join(known_tenants, on="tenant_id", how="left")
            .with_columns(
                (pl.col("_row_idx").rank("ordinal").over("event_id") > 1).alias("_is_dup"),
                pl.col("tenant_id").is_null().alias("_is_null_tenant"),
                (pl.col("duration_ms") < 0).alias("_is_neg_dur"),
                (pl.col("tenant_id").is_not_null() & pl.col("_tenant_exists").is_null()).alias(
                    "_is_orphan_tenant"
                ),
            )
            .with_columns(
                pl.concat_list(
                    [
                        pl.when(pl.col("_is_dup")).then(pl.lit("duplicate_event_id")),
                        pl.when(pl.col("_is_null_tenant")).then(pl.lit("null_tenant_id")),
                        pl.when(pl.col("_is_neg_dur")).then(pl.lit("negative_duration_ms")),
                        pl.when(pl.col("_is_orphan_tenant")).then(pl.lit("orphan_tenant_id")),
                    ]
                )
                .list.drop_nulls()
                .list.join("|")
                .alias("_failure_reasons")
            )
        )

        invalid_mask = pl.col("_failure_reasons") != ""
        flag_cols = [
            "_row_idx",
            "_tenant_exists",
            "_is_dup",
            "_is_null_tenant",
            "_is_neg_dur",
            "_is_orphan_tenant",
        ]

        quarantine_df = (
            staged.filter(invalid_mask)
            .drop(flag_cols)
            .with_columns(
                pl.lit("telemetry_events").alias("_source_table"),
                pl.lit(quarantined_at).alias("_quarantined_at"),
            )
        )

        # Exact per-rule violation counts (a single row may violate more than one rule)
        reason_counts = {
            "duplicate_event_id": int(staged.filter(pl.col("_is_dup")).height),
            "null_tenant_id": int(staged.filter(pl.col("_is_null_tenant")).height),
            "negative_duration_ms": int(staged.filter(pl.col("_is_neg_dur")).height),
            "orphan_tenant_id": int(staged.filter(pl.col("_is_orphan_tenant")).height),
        }

        silver_df = (
            staged.filter(~invalid_mask)
            .drop([*flag_cols, "_failure_reasons"])
            .with_columns(
                pl.col("event_ts").dt.convert_time_zone("UTC").dt.date().alias("event_date_utc"),
                (pl.col("event_ts").dt.convert_time_zone("UTC").dt.date() < pl.col("_source_dt"))
                .fill_null(False)
                .alias("is_late_arrival"),
                (pl.col("status_code") >= 400).alias("is_error"),
            )
            .sort(["event_ts", "event_id"])
        )

        return silver_df, quarantine_df, reason_counts

    @staticmethod
    def _build_subscriptions_scd2(bronze_subs: pl.DataFrame) -> pl.DataFrame:
        """Build non-overlapping SCD Type 2 subscription history per tenant."""
        deduped = (
            bronze_subs.sort("_ingested_at", descending=True)
            .unique(subset=["event_id"], keep="first")
            .sort(["tenant_id", "event_ts", "event_id"])
        )

        with_intervals = deduped.with_columns(
            pl.col("event_ts").alias("valid_from"),
            pl.col("event_ts").shift(-1).over("tenant_id").alias("valid_to"),
            pl.int_range(1, pl.len() + 1).over("tenant_id").alias("version_num"),
            pl.when(pl.col("event_type") == "churned")
            .then(pl.lit("churned"))
            .otherwise(pl.lit("active"))
            .alias("subscription_status"),
        ).with_columns(
            pl.col("valid_to").is_null().alias("is_current"),
            pl.format(
                "{}_v{}",
                pl.col("tenant_id"),
                pl.col("version_num").cast(pl.String).str.zfill(3),
            ).alias("subscription_sk"),
        )

        # Compute deterministic attribute hash for change tracking
        hashes = [
            hashlib.sha256(f"{tier}|{seats}|{mrr:.2f}|{cycle}|{status}".encode()).hexdigest()[:16]
            for tier, seats, mrr, cycle, status in zip(
                with_intervals["plan_tier"].to_list(),
                with_intervals["contracted_seats"].to_list(),
                with_intervals["mrr_usd"].to_list(),
                with_intervals["billing_cycle"].to_list(),
                with_intervals["subscription_status"].to_list(),
                strict=True,
            )
        ]

        return with_intervals.with_columns(pl.Series("row_hash", hashes)).select(
            [
                "subscription_sk",
                "tenant_id",
                "version_num",
                "plan_tier",
                "contracted_seats",
                "mrr_usd",
                "billing_cycle",
                "subscription_status",
                "event_type",
                "valid_from",
                "valid_to",
                "is_current",
                "row_hash",
            ]
        )

    @staticmethod
    def _clean_tickets(
        bronze_tickets: pl.DataFrame, valid_tenant_ids: pl.DataFrame
    ) -> pl.DataFrame:
        return (
            bronze_tickets.sort("_ingested_at", descending=True)
            .unique(subset=["ticket_id"], keep="first")
            .join(valid_tenant_ids, on="tenant_id", how="semi")
            .with_columns(
                ((pl.col("resolved_at") - pl.col("created_at")).dt.total_seconds() / 3600.0)
                .round(2)
                .alias("resolution_hours"),
                pl.col("resolved_at").is_null().alias("is_open"),
            )
            .sort(["created_at", "ticket_id"])
        )

    @staticmethod
    def _clean_invoices(
        bronze_invoices: pl.DataFrame, valid_tenant_ids: pl.DataFrame
    ) -> pl.DataFrame:
        return (
            bronze_invoices.sort("_ingested_at", descending=True)
            .unique(subset=["invoice_id"], keep="first")
            .join(valid_tenant_ids, on="tenant_id", how="semi")
            .with_columns(
                ((pl.col("paid_at") - pl.col("issued_at")).dt.total_seconds() / 86_400.0)
                .round(2)
                .alias("days_to_pay"),
                pl.col("payment_status").is_in(["past_due", "failed"]).alias("is_delinquent"),
            )
            .sort(["issued_at", "invoice_id"])
        )


def current_delta_versions(settings: LakehouseSettings) -> dict[str, dict[str, int]]:
    """Inspect current Delta commit versions across bronze, silver, and observability."""
    summary: dict[str, dict[str, int]] = {"bronze": {}, "silver": {}, "observability": {}}
    layer_dirs = {
        "bronze": settings.bronze_dir,
        "silver": settings.silver_dir,
        "observability": settings.observability_dir,
    }
    for layer, root in layer_dirs.items():
        if not root.exists():
            continue
        for child in sorted(root.iterdir()):
            if child.is_dir() and table_exists(child):
                summary[layer][child.name] = table_version(child)
    return summary
