"""Leakage-free Point-in-Time (ASOF) Feature Store with Delta time-travel pinning."""

from __future__ import annotations

import json
import time
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from uuid import uuid4

import duckdb
import polars as pl
from pydantic import BaseModel, Field

from feature_lakehouse.config import LakehouseSettings
from feature_lakehouse.features.registry import (
    FEATURE_SPEC_VERSION,
    feature_columns,
    feature_spec_hash,
)
from feature_lakehouse.storage.delta import read_delta, table_version, write_delta

SILVER_FEATURE_SOURCES: tuple[str, ...] = (
    "tenants",
    "telemetry_events",
    "dim_subscriptions_scd2",
    "support_tickets",
    "invoices",
)


class FeatureBuildReport(BaseModel):
    """Structured summary emitted by FeatureStoreBuilder.build()."""

    snapshot_id: str
    built_at: datetime
    duration_ms: int
    spec_version: str
    spec_hash: str
    warmup_days: int
    horizon_days: int
    snapshot_dates: int
    daily_kpi_rows: int
    feature_snapshot_rows: int
    training_rows: int
    positive_labels: int
    positive_rate: float
    censored_rows_excluded: int
    silver_versions: dict[str, int] = Field(default_factory=dict)
    gold_versions: dict[str, int] = Field(default_factory=dict)


class FeatureStoreBuilder:
    """Computes Gold daily KPIs, Point-in-Time feature snapshots, and training datasets.

    All feature calculations enforce a strict causal cutoff ``< as_of_ts`` in UTC
    and pin Silver Delta commit versions so any historical training dataset can be
    reproduced bit-for-bit via Delta time travel.
    """

    def __init__(self, settings: LakehouseSettings) -> None:
        self.settings = settings

    def _load_silver_sources(
        self,
        pinned_versions: dict[str, int] | None = None,
    ) -> tuple[dict[str, pl.DataFrame], dict[str, int]]:
        frames: dict[str, pl.DataFrame] = {}
        versions: dict[str, int] = {}
        for name in SILVER_FEATURE_SOURCES:
            path = self.settings.silver_dir / name
            ver = (
                pinned_versions[name]
                if pinned_versions is not None and name in pinned_versions
                else table_version(path)
            )
            frames[name] = read_delta(path, version=ver)
            versions[name] = ver
        return frames, versions

    @staticmethod
    def _build_daily_kpis(silver_tel: pl.DataFrame) -> pl.DataFrame:
        """Compute Gold daily telemetry KPIs per tenant in UTC."""
        con = duckdb.connect(database=":memory:")
        try:
            con.execute("SET TimeZone = 'UTC'")
            con.register("s_tel", silver_tel.to_arrow())
            arrow_tbl = con.sql(
                """
                SELECT
                    tenant_id,
                    event_date_utc,
                    COUNT(*)::BIGINT AS total_events,
                    COUNT(DISTINCT user_id)::BIGINT AS active_users,
                    ROUND(SUM(compute_units), 3)::DOUBLE AS total_compute_units,
                    PERCENTILE_CONT(0.50) WITHIN GROUP (ORDER BY duration_ms)::DOUBLE
                        AS p50_duration_ms,
                    PERCENTILE_CONT(0.95) WITHIN GROUP (ORDER BY duration_ms)::DOUBLE
                        AS p95_duration_ms,
                    SUM(CASE WHEN is_error THEN 1 ELSE 0 END)::BIGINT AS error_events,
                    SUM(CASE WHEN is_late_arrival THEN 1 ELSE 0 END)::BIGINT
                        AS late_arrival_events,
                    SUM(CASE WHEN module = 'api_export' THEN 1 ELSE 0 END)::BIGINT
                        AS api_export_events,
                    SUM(CASE WHEN module = 'grid_sim' THEN 1 ELSE 0 END)::BIGINT
                        AS grid_sim_events
                FROM s_tel
                GROUP BY tenant_id, event_date_utc
                ORDER BY event_date_utc, tenant_id
                """
            ).to_arrow_table()
        finally:
            con.close()
        df = pl.from_arrow(arrow_tbl)
        assert isinstance(df, pl.DataFrame)
        return df

    @staticmethod
    def compute_features_from_frames(
        *,
        frames: dict[str, pl.DataFrame],
        as_of_dates: list[date],
    ) -> pl.DataFrame:
        """Compute leakage-free point-in-time features for ``as_of_dates`` in DuckDB.

        Every event across telemetry, SCD Type 2 subscriptions, support tickets,
        and invoices is strictly gated to ``timestamp < as_of_ts`` (00:00:00 UTC).
        """
        if not as_of_dates:
            msg = "as_of_dates must contain at least one date"
            raise ValueError(msg)

        unique_dates = sorted(set(as_of_dates))
        spine_df = pl.DataFrame(
            {
                "as_of_date": unique_dates,
                "as_of_ts": [datetime(d.year, d.month, d.day, tzinfo=UTC) for d in unique_dates],
            },
            schema={
                "as_of_date": pl.Date(),
                "as_of_ts": pl.Datetime("us", "UTC"),
            },
        )

        con = duckdb.connect(database=":memory:")
        try:
            con.execute("SET TimeZone = 'UTC'")
            con.register("date_spine", spine_df.to_arrow())
            con.register("s_tenants", frames["tenants"].to_arrow())
            con.register("s_tel", frames["telemetry_events"].to_arrow())
            con.register("s_scd2", frames["dim_subscriptions_scd2"].to_arrow())
            con.register("s_tickets", frames["support_tickets"].to_arrow())
            con.register("s_invoices", frames["invoices"].to_arrow())

            arrow_tbl = con.sql(
                """
                WITH active_spine AS (
                    SELECT
                        d.as_of_date,
                        d.as_of_ts,
                        s.tenant_id,
                        t.industry_segment,
                        s.plan_tier,
                        s.billing_cycle,
                        s.contracted_seats::BIGINT AS contracted_seats,
                        s.mrr_usd::DOUBLE AS mrr_usd,
                        s.version_num::BIGINT AS subscription_version_num,
                        GREATEST(
                            0,
                            date_diff(
                                'day',
                                CAST(timezone('UTC', t.created_at) AS DATE),
                                d.as_of_date
                            )
                        )::BIGINT AS tenure_days
                    FROM date_spine d
                    INNER JOIN s_scd2 s
                        ON s.valid_from <= d.as_of_ts
                        AND (s.valid_to IS NULL OR d.as_of_ts < s.valid_to)
                        AND s.subscription_status = 'active'
                    INNER JOIN s_tenants t
                        ON s.tenant_id = t.tenant_id
                ),
                tel_agg AS (
                    SELECT
                        a.as_of_date,
                        a.tenant_id,
                        COUNT(*) FILTER (
                            WHERE e.event_ts >= a.as_of_ts - INTERVAL 7 DAYS
                        )::BIGINT AS events_7d,
                        COUNT(*)::BIGINT AS events_30d,
                        COUNT(DISTINCT e.user_id) FILTER (
                            WHERE e.event_ts >= a.as_of_ts - INTERVAL 7 DAYS
                        )::BIGINT AS active_users_7d,
                        COUNT(DISTINCT e.user_id)::BIGINT AS active_users_30d,
                        COALESCE(
                            SUM(e.compute_units) FILTER (
                                WHERE e.event_ts >= a.as_of_ts - INTERVAL 7 DAYS
                            ),
                            0.0
                        )::DOUBLE AS compute_units_7d,
                        COALESCE(
                            AVG(CASE WHEN e.module = 'api_export' THEN 1.0 ELSE 0.0 END) FILTER (
                                WHERE e.event_ts >= a.as_of_ts - INTERVAL 7 DAYS
                            ),
                            0.0
                        )::DOUBLE AS api_export_share_7d,
                        date_diff(
                            'day',
                            CAST(timezone('UTC', MAX(e.event_ts)) AS DATE),
                            a.as_of_date
                        )::BIGINT AS days_since_last_event,
                        COALESCE(
                            PERCENTILE_CONT(0.95) WITHIN GROUP (ORDER BY e.duration_ms) FILTER (
                                WHERE e.event_ts >= a.as_of_ts - INTERVAL 7 DAYS
                            ),
                            0.0
                        )::DOUBLE AS p95_duration_ms_7d,
                        COALESCE(
                            PERCENTILE_CONT(0.95) WITHIN GROUP (ORDER BY e.duration_ms),
                            0.0
                        )::DOUBLE AS p95_duration_ms_30d,
                        COALESCE(
                            AVG(CASE WHEN e.is_error THEN 1.0 ELSE 0.0 END) FILTER (
                                WHERE e.event_ts >= a.as_of_ts - INTERVAL 7 DAYS
                            ),
                            0.0
                        )::DOUBLE AS error_rate_7d,
                        COALESCE(
                            AVG(CASE WHEN e.is_error THEN 1.0 ELSE 0.0 END),
                            0.0
                        )::DOUBLE AS error_rate_30d
                    FROM active_spine a
                    INNER JOIN s_tel e
                        ON e.tenant_id = a.tenant_id
                        AND e.event_ts >= a.as_of_ts - INTERVAL 30 DAYS
                        AND e.event_ts < a.as_of_ts
                    GROUP BY a.as_of_date, a.tenant_id
                ),
                ticket_agg AS (
                    SELECT
                        a.as_of_date,
                        a.tenant_id,
                        COUNT(*) FILTER (
                            WHERE k.created_at >= a.as_of_ts - INTERVAL 14 DAYS
                        )::BIGINT AS tickets_14d,
                        COUNT(*) FILTER (
                            WHERE k.created_at >= a.as_of_ts - INTERVAL 30 DAYS
                        )::BIGINT AS tickets_30d,
                        COUNT(*) FILTER (
                            WHERE k.created_at >= a.as_of_ts - INTERVAL 14 DAYS
                              AND k.severity IN ('P1', 'P2')
                        )::BIGINT AS high_sev_tickets_14d,
                        COUNT(*) FILTER (
                            WHERE k.created_at >= a.as_of_ts - INTERVAL 30 DAYS
                              AND k.is_escalated
                        )::BIGINT AS escalated_tickets_30d,
                        COUNT(*) FILTER (
                            WHERE k.resolved_at IS NULL OR k.resolved_at >= a.as_of_ts
                        )::BIGINT AS open_tickets_as_of,
                        AVG(k.csat_score) FILTER (
                            WHERE k.resolved_at IS NOT NULL
                              AND k.resolved_at < a.as_of_ts
                              AND k.resolved_at >= a.as_of_ts - INTERVAL 30 DAYS
                        )::DOUBLE AS avg_csat_30d
                    FROM active_spine a
                    INNER JOIN s_tickets k
                        ON k.tenant_id = a.tenant_id
                        AND k.created_at < a.as_of_ts
                    GROUP BY a.as_of_date, a.tenant_id
                ),
                invoice_agg AS (
                    SELECT
                        a.as_of_date,
                        a.tenant_id,
                        COUNT(*)::BIGINT AS invoices_60d,
                        COUNT(*) FILTER (
                            WHERE i.due_at < a.as_of_ts
                              AND (i.paid_at IS NULL OR i.paid_at >= a.as_of_ts)
                        )::BIGINT AS delinquent_invoices_60d
                    FROM active_spine a
                    INNER JOIN s_invoices i
                        ON i.tenant_id = a.tenant_id
                        AND i.issued_at >= a.as_of_ts - INTERVAL 60 DAYS
                        AND i.issued_at < a.as_of_ts
                    GROUP BY a.as_of_date, a.tenant_id
                )
                SELECT
                    a.tenant_id,
                    a.as_of_date,
                    a.as_of_ts,
                    a.plan_tier,
                    a.billing_cycle,
                    a.industry_segment,
                    a.contracted_seats,
                    a.mrr_usd,
                    a.subscription_version_num,
                    a.tenure_days,
                    COALESCE(t.events_7d, 0)::BIGINT AS events_7d,
                    COALESCE(t.events_30d, 0)::BIGINT AS events_30d,
                    ROUND(
                        (COALESCE(t.events_7d, 0)::DOUBLE / 7.0)
                        / ((COALESCE(t.events_30d, 0)::DOUBLE / 30.0) + 0.1),
                        6
                    )::DOUBLE AS events_ratio_7d_vs_30d,
                    COALESCE(t.active_users_7d, 0)::BIGINT AS active_users_7d,
                    COALESCE(t.active_users_30d, 0)::BIGINT AS active_users_30d,
                    ROUND(
                        LEAST(
                            1.0,
                            COALESCE(t.active_users_7d, 0)::DOUBLE
                            / GREATEST(1, a.contracted_seats)::DOUBLE
                        ),
                        6
                    )::DOUBLE AS seat_utilization_7d,
                    ROUND(COALESCE(t.compute_units_7d, 0.0), 4)::DOUBLE AS compute_units_7d,
                    ROUND(COALESCE(t.api_export_share_7d, 0.0), 6)::DOUBLE AS api_export_share_7d,
                    COALESCE(t.days_since_last_event, 30)::BIGINT AS days_since_last_event,
                    ROUND(COALESCE(t.p95_duration_ms_7d, 0.0), 2)::DOUBLE AS p95_duration_ms_7d,
                    ROUND(COALESCE(t.p95_duration_ms_30d, 0.0), 2)::DOUBLE AS p95_duration_ms_30d,
                    ROUND(
                        CASE
                            WHEN COALESCE(t.p95_duration_ms_30d, 0.0) > 0.0
                            THEN COALESCE(t.p95_duration_ms_7d, 0.0) / t.p95_duration_ms_30d
                            ELSE 1.0
                        END,
                        6
                    )::DOUBLE AS latency_ratio_7d_vs_30d,
                    ROUND(COALESCE(t.error_rate_7d, 0.0), 6)::DOUBLE AS error_rate_7d,
                    ROUND(COALESCE(t.error_rate_30d, 0.0), 6)::DOUBLE AS error_rate_30d,
                    COALESCE(k.tickets_14d, 0)::BIGINT AS tickets_14d,
                    COALESCE(k.tickets_30d, 0)::BIGINT AS tickets_30d,
                    COALESCE(k.high_sev_tickets_14d, 0)::BIGINT AS high_sev_tickets_14d,
                    COALESCE(k.escalated_tickets_30d, 0)::BIGINT AS escalated_tickets_30d,
                    COALESCE(k.open_tickets_as_of, 0)::BIGINT AS open_tickets_as_of,
                    ROUND(COALESCE(k.avg_csat_30d, 4.0), 4)::DOUBLE AS avg_csat_30d,
                    COALESCE(inv.invoices_60d, 0)::BIGINT AS invoices_60d,
                    COALESCE(inv.delinquent_invoices_60d, 0)::BIGINT AS delinquent_invoices_60d
                FROM active_spine a
                LEFT JOIN tel_agg t
                    ON a.as_of_date = t.as_of_date AND a.tenant_id = t.tenant_id
                LEFT JOIN ticket_agg k
                    ON a.as_of_date = k.as_of_date AND a.tenant_id = k.tenant_id
                LEFT JOIN invoice_agg inv
                    ON a.as_of_date = inv.as_of_date AND a.tenant_id = inv.tenant_id
                ORDER BY a.as_of_date, a.tenant_id
                """
            ).to_arrow_table()
        finally:
            con.close()

        df = pl.from_arrow(arrow_tbl)
        assert isinstance(df, pl.DataFrame)
        return df.with_columns(pl.col("as_of_ts").dt.convert_time_zone("UTC"))

    @staticmethod
    def _attach_right_censored_labels(
        *,
        features_df: pl.DataFrame,
        scd2_df: pl.DataFrame,
        max_observed_date: date,
        horizon_days: int,
    ) -> tuple[pl.DataFrame, int]:
        """Join forward churn target in ``(as_of_ts, as_of_ts + horizon_days]`` with censoring."""
        cutoff_label_date = max_observed_date - timedelta(days=horizon_days)
        eligible = features_df.filter(pl.col("as_of_date") <= cutoff_label_date)
        censored_excluded = features_df.height - eligible.height

        churns = (
            scd2_df.filter(pl.col("event_type") == "churned")
            .select(["tenant_id", pl.col("valid_from").alias("churn_ts")])
            .unique(subset=["tenant_id"], keep="first")
        )

        labeled = (
            eligible.join(churns, on="tenant_id", how="left")
            .with_columns(
                (
                    pl.col("churn_ts").is_not_null()
                    & (pl.col("churn_ts") > pl.col("as_of_ts"))
                    & (pl.col("churn_ts") <= (pl.col("as_of_ts") + pl.duration(days=horizon_days)))
                )
                .cast(pl.Int64)
                .alias("churn_within_horizon")
            )
            .drop("churn_ts")
            .sort(["as_of_date", "tenant_id"])
        )
        return labeled, censored_excluded

    def compute_features_for_dates(
        self,
        as_of_dates: list[date],
        *,
        pinned_versions: dict[str, int] | None = None,
    ) -> tuple[pl.DataFrame, dict[str, int]]:
        """Public helper to compute point-in-time features for explicit dates & Delta versions."""
        frames, versions = self._load_silver_sources(pinned_versions=pinned_versions)
        df = self.compute_features_from_frames(frames=frames, as_of_dates=as_of_dates)
        return df, versions

    def build(
        self,
        *,
        warmup_days: int = 7,
        horizon_days: int = 14,
        pinned_versions: dict[str, int] | None = None,
    ) -> FeatureBuildReport:
        """Materialize Gold daily KPIs, Point-in-Time feature store, training set & lineage."""
        t0 = time.perf_counter()
        snapshot_id = f"feat_{datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')}_{uuid4().hex[:6]}"
        built_at = datetime.now(UTC)
        spec_hash = feature_spec_hash()

        frames, silver_versions = self._load_silver_sources(pinned_versions=pinned_versions)
        daily_kpis = self._build_daily_kpis(frames["telemetry_events"])

        min_date_val = daily_kpis["event_date_utc"].min()
        max_date_val = daily_kpis["event_date_utc"].max()
        if not isinstance(min_date_val, date) or not isinstance(max_date_val, date):
            msg = "Silver telemetry_events is empty; cannot construct feature snapshots."
            raise ValueError(msg)

        # Include snapshot date right after max_date_val for live scoring of full observed history
        first_snap = min(min_date_val + timedelta(days=warmup_days), max_date_val)
        last_snap = max_date_val + timedelta(days=1)
        span_days = (last_snap - first_snap).days + 1
        as_of_dates = [first_snap + timedelta(days=i) for i in range(span_days)]

        features_df = self.compute_features_from_frames(frames=frames, as_of_dates=as_of_dates)

        # Sanity-verify every registered feature exists in exact order
        expected_cols = ["tenant_id", "as_of_date", "as_of_ts", *feature_columns()]
        features_df = features_df.select(expected_cols)

        training_df, censored_excluded = self._attach_right_censored_labels(
            features_df=features_df,
            scd2_df=frames["dim_subscriptions_scd2"],
            max_observed_date=max_date_val,
            horizon_days=horizon_days,
        )

        gold_versions: dict[str, int] = {
            "tenant_daily_kpis": write_delta(
                daily_kpis,
                self.settings.gold_dir / "tenant_daily_kpis",
                mode="overwrite",
                schema_mode="overwrite",
            ),
            "tenant_feature_snapshots": write_delta(
                features_df,
                self.settings.gold_dir / "tenant_feature_snapshots",
                mode="overwrite",
                schema_mode="overwrite",
            ),
            "training_dataset": write_delta(
                training_df,
                self.settings.gold_dir / "training_dataset",
                mode="overwrite",
                schema_mode="overwrite",
            ),
        }

        positives = int(training_df["churn_within_horizon"].sum()) if training_df.height > 0 else 0
        pos_rate = round(positives / training_df.height, 4) if training_df.height > 0 else 0.0
        elapsed = int((time.perf_counter() - t0) * 1000)

        lineage_schema: dict[str, pl.DataType] = {
            "snapshot_id": pl.String(),
            "built_at": pl.Datetime("us", "UTC"),
            "spec_version": pl.String(),
            "spec_hash": pl.String(),
            "warmup_days": pl.Int64(),
            "horizon_days": pl.Int64(),
            "feature_snapshot_rows": pl.Int64(),
            "training_rows": pl.Int64(),
            "positive_labels": pl.Int64(),
            "censored_rows_excluded": pl.Int64(),
            "silver_versions_json": pl.String(),
            "gold_versions_json": pl.String(),
        }
        lineage_row = pl.DataFrame(
            [
                {
                    "snapshot_id": snapshot_id,
                    "built_at": built_at,
                    "spec_version": FEATURE_SPEC_VERSION,
                    "spec_hash": spec_hash,
                    "warmup_days": warmup_days,
                    "horizon_days": horizon_days,
                    "feature_snapshot_rows": features_df.height,
                    "training_rows": training_df.height,
                    "positive_labels": positives,
                    "censored_rows_excluded": censored_excluded,
                    "silver_versions_json": json.dumps(silver_versions, sort_keys=True),
                    "gold_versions_json": json.dumps(gold_versions, sort_keys=True),
                }
            ],
            schema=lineage_schema,
        )
        gold_versions["feature_lineage_registry"] = write_delta(
            lineage_row,
            self.settings.gold_dir / "feature_lineage_registry",
            mode="append",
        )

        return FeatureBuildReport(
            snapshot_id=snapshot_id,
            built_at=built_at,
            duration_ms=elapsed,
            spec_version=FEATURE_SPEC_VERSION,
            spec_hash=spec_hash,
            warmup_days=warmup_days,
            horizon_days=horizon_days,
            snapshot_dates=len(as_of_dates),
            daily_kpi_rows=daily_kpis.height,
            feature_snapshot_rows=features_df.height,
            training_rows=training_df.height,
            positive_labels=positives,
            positive_rate=pos_rate,
            censored_rows_excluded=censored_excluded,
            silver_versions=silver_versions,
            gold_versions=gold_versions,
        )


def gold_delta_versions(gold_dir: Path) -> dict[str, int]:
    """Return current Delta commit versions for all materialized Gold tables."""
    if not gold_dir.exists():
        return {}
    out: dict[str, int] = {}
    for child in sorted(gold_dir.iterdir()):
        if child.is_dir() and (child / "_delta_log").is_dir():
            out[child.name] = table_version(child)
    return out
