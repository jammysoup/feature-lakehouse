"""Tests for Feature Registry, Point-in-Time anti-leakage, and Delta time-travel pinning."""

from __future__ import annotations

import json
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import polars as pl
import pytest

from feature_lakehouse.config import LakehouseSettings
from feature_lakehouse.features import (
    FEATURE_DEFINITIONS,
    FeatureStoreBuilder,
    feature_columns,
    feature_spec_hash,
)
from feature_lakehouse.simulator.generator import TelemetrySimulator
from feature_lakehouse.simulator.schemas import SimulationConfig
from feature_lakehouse.storage.delta import read_delta
from feature_lakehouse.storage.medallion import BronzeIngestor, SilverTransformer


def _build_silver_env(
    tmp_path: Path,
    *,
    num_tenants: int = 50,
    num_days: int = 40,
    seed: int = 42,
    scale_events: float = 0.35,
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
            scale_events=scale_events,
        )
    ).run()
    BronzeIngestor(settings).run()
    SilverTransformer(settings).run()
    return settings


def test_feature_registry_uniqueness_and_hash_stability() -> None:
    cols = feature_columns()
    assert len(cols) == len(FEATURE_DEFINITIONS)
    assert len(set(cols)) == len(cols)
    assert feature_spec_hash() == feature_spec_hash()
    assert len(feature_spec_hash()) == 16


@pytest.mark.integration
def test_future_mutation_invariance_proves_zero_leakage(tmp_path: Path) -> None:
    """Mutating telemetry, tickets, invoices, and SCD2 at >= as_of_ts must not change features."""
    settings = _build_silver_env(tmp_path, num_tenants=45, num_days=30, seed=19)
    builder = FeatureStoreBuilder(settings)
    cutoff_date = date(2026, 1, 18)
    cutoff_ts = datetime(2026, 1, 18, 0, 0, 0, tzinfo=UTC)

    baseline_df, _ = builder.compute_features_for_dates([cutoff_date])
    assert baseline_df.height > 0

    # Load clean Silver frames and violently mutate every table AT OR AFTER cutoff_ts
    frames = {
        "tenants": read_delta(settings.silver_dir / "tenants"),
        "telemetry_events": read_delta(settings.silver_dir / "telemetry_events"),
        "dim_subscriptions_scd2": read_delta(settings.silver_dir / "dim_subscriptions_scd2"),
        "support_tickets": read_delta(settings.silver_dir / "support_tickets"),
        "invoices": read_delta(settings.silver_dir / "invoices"),
    }

    sample_tenants = baseline_df["tenant_id"].head(10).to_list()

    # 1. Inject massive future error/latency telemetry right at cutoff_ts and 2 days after
    tel_template = frames["telemetry_events"].head(1)
    future_tel_rows = [
        tel_template.with_columns(
            pl.lit(f"evt_future_{idx:05d}").alias("event_id"),
            pl.lit(sample_tenants[idx % len(sample_tenants)]).alias("tenant_id"),
            pl.lit(cutoff_ts + timedelta(seconds=idx * 60)).alias("event_ts"),
            pl.lit(99_999).alias("duration_ms"),
            pl.lit(500).alias("status_code"),
            pl.lit(True).alias("is_error"),
            pl.lit(cutoff_date).alias("event_date_utc"),
        )
        for idx in range(50)
    ]
    frames["telemetry_events"] = pl.concat(
        [frames["telemetry_events"], *future_tel_rows], how="vertical_relaxed"
    )

    # 2. Mutate tickets: resolve pre-cutoff open tickets AFTER cutoff_ts with CSAT=1,
    #    and inject brand-new post-cutoff P1 escalated tickets
    mutated_tickets = frames["support_tickets"].with_columns(
        pl.when(pl.col("resolved_at").is_null() & (pl.col("created_at") < cutoff_ts))
        .then(pl.lit(cutoff_ts + timedelta(days=2)))
        .otherwise(pl.col("resolved_at"))
        .alias("resolved_at"),
        pl.when(pl.col("resolved_at").is_null() & (pl.col("created_at") < cutoff_ts))
        .then(pl.lit(1))
        .otherwise(pl.col("csat_score"))
        .alias("csat_score"),
    )
    tkt_template = mutated_tickets.head(1)
    future_tkt_rows = [
        tkt_template.with_columns(
            pl.lit(f"tkt_future_{idx:04d}").alias("ticket_id"),
            pl.lit(sample_tenants[idx % len(sample_tenants)]).alias("tenant_id"),
            pl.lit(cutoff_ts + timedelta(minutes=idx + 1)).alias("created_at"),
            pl.lit(None, dtype=pl.Datetime("us", "UTC")).alias("resolved_at"),
            pl.lit("P1").alias("severity"),
            pl.lit(True).alias("is_escalated"),
            pl.lit(1).alias("csat_score"),
        )
        for idx in range(25)
    ]
    frames["support_tickets"] = pl.concat(
        [mutated_tickets, *future_tkt_rows], how="vertical_relaxed"
    )

    # 3. Mutate invoices: pay unpaid pre-cutoff invoices AFTER cutoff_ts, plus add future invoices
    mutated_invoices = frames["invoices"].with_columns(
        pl.when(pl.col("paid_at").is_null() & (pl.col("issued_at") < cutoff_ts))
        .then(pl.lit(cutoff_ts + timedelta(days=3)))
        .otherwise(pl.col("paid_at"))
        .alias("paid_at")
    )
    inv_template = mutated_invoices.head(1)
    future_inv_rows = [
        inv_template.with_columns(
            pl.lit(f"inv_future_{idx:04d}").alias("invoice_id"),
            pl.lit(sample_tenants[idx % len(sample_tenants)]).alias("tenant_id"),
            pl.lit(cutoff_ts + timedelta(hours=idx + 1)).alias("issued_at"),
            pl.lit(cutoff_ts + timedelta(days=14)).alias("due_at"),
            pl.lit(None, dtype=pl.Datetime("us", "UTC")).alias("paid_at"),
            pl.lit("failed").alias("payment_status"),
        )
        for idx in range(15)
    ]
    frames["invoices"] = pl.concat([mutated_invoices, *future_inv_rows], how="vertical_relaxed")

    # 4. Mutate SCD2: close current rows at cutoff_ts + 2d and append post-cutoff churn rows
    future_churn_ts = cutoff_ts + timedelta(days=2)
    scd2 = frames["dim_subscriptions_scd2"]
    target_set = set(sample_tenants[:5])
    closed_scd2 = scd2.with_columns(
        pl.when(pl.col("is_current") & pl.col("tenant_id").is_in(target_set))
        .then(pl.lit(future_churn_ts))
        .otherwise(pl.col("valid_to"))
        .alias("valid_to"),
        pl.when(pl.col("is_current") & pl.col("tenant_id").is_in(target_set))
        .then(pl.lit(False))
        .otherwise(pl.col("is_current"))
        .alias("is_current"),
    )
    future_churn_rows = (
        scd2.filter(pl.col("is_current") & pl.col("tenant_id").is_in(target_set))
        .with_columns(
            (pl.col("version_num") + 1).alias("version_num"),
            pl.lit(0).alias("contracted_seats"),
            pl.lit(0.0).alias("mrr_usd"),
            pl.lit("churned").alias("subscription_status"),
            pl.lit("churned").alias("event_type"),
            pl.lit(future_churn_ts).alias("valid_from"),
            pl.lit(None, dtype=pl.Datetime("us", "UTC")).alias("valid_to"),
            pl.lit(True).alias("is_current"),
        )
        .with_columns(
            pl.format(
                "{}_v{}",
                pl.col("tenant_id"),
                pl.col("version_num").cast(pl.String).str.zfill(3),
            ).alias("subscription_sk")
        )
    )
    frames["dim_subscriptions_scd2"] = pl.concat(
        [closed_scd2, future_churn_rows], how="vertical_relaxed"
    )

    mutated_df = builder.compute_features_from_frames(frames=frames, as_of_dates=[cutoff_date])

    # Mathematical anti-leakage proof: every tenant and every feature column must match bit-for-bit
    assert mutated_df.equals(baseline_df)


@pytest.mark.integration
def test_delta_time_travel_reproduces_exact_historical_snapshot(tmp_path: Path) -> None:
    """Pinning Silver Delta versions must reproduce v0 features even after Silver is overwritten."""
    settings = _build_silver_env(tmp_path, num_tenants=30, num_days=25, seed=7)
    builder = FeatureStoreBuilder(settings)
    snap_date = date(2026, 1, 15)

    v0_report = builder.build(warmup_days=7, horizon_days=7)
    v0_features = read_delta(settings.gold_dir / "tenant_feature_snapshots").filter(
        pl.col("as_of_date") == snap_date
    )
    assert v0_features.height > 0

    # Overwrite landing -> Bronze -> Silver with a new seed (advancing Silver to v1)
    TelemetrySimulator(
        SimulationConfig(
            num_tenants=30,
            num_days=25,
            start_date=date(2026, 1, 1),
            seed=999,
            profile="drift",
            output_dir=settings.landing_dir,
            scale_events=0.35,
        )
    ).run()
    BronzeIngestor(settings).run(force=True)
    SilverTransformer(settings).run()

    v1_features, v1_versions = builder.compute_features_for_dates([snap_date])
    assert v1_versions["telemetry_events"] > v0_report.silver_versions["telemetry_events"]
    assert not v1_features.equals(v0_features)

    # Time-travel back to v0 Silver Delta commits -> bit-for-bit match!
    replayed_v0, replayed_versions = builder.compute_features_for_dates(
        [snap_date], pinned_versions=v0_report.silver_versions
    )
    assert replayed_versions == v0_report.silver_versions
    assert replayed_v0.equals(v0_features)


@pytest.mark.integration
def test_right_censoring_and_churned_tenant_exclusion(tmp_path: Path) -> None:
    """Training set must exclude right-censored dates and never score already-churned tenants."""
    settings = _build_silver_env(tmp_path, num_tenants=90, num_days=45, seed=9, scale_events=0.3)
    builder = FeatureStoreBuilder(settings)
    horizon = 14
    report = builder.build(warmup_days=7, horizon_days=horizon)

    assert report.censored_rows_excluded > 0
    assert report.positive_labels > 0

    daily_kpis = read_delta(settings.gold_dir / "tenant_daily_kpis")
    max_obs = daily_kpis["event_date_utc"].max()
    assert isinstance(max_obs, date)

    training_df = read_delta(settings.gold_dir / "training_dataset")
    max_train_date = training_df["as_of_date"].max()
    assert isinstance(max_train_date, date)
    assert max_train_date <= max_obs - timedelta(days=horizon)

    # Churned tenants must never appear in snapshots strictly after their churn_ts
    snapshots = read_delta(settings.gold_dir / "tenant_feature_snapshots")
    scd2 = read_delta(settings.silver_dir / "dim_subscriptions_scd2")
    churns = scd2.filter(pl.col("event_type") == "churned").select(
        ["tenant_id", pl.col("valid_from").alias("churn_ts")]
    )
    post_churn_rows = snapshots.join(churns, on="tenant_id", how="inner").filter(
        pl.col("as_of_ts") >= pl.col("churn_ts")
    )
    assert post_churn_rows.height == 0

    # Lineage registry records pinned Silver versions and spec_hash
    lineage = read_delta(settings.gold_dir / "feature_lineage_registry")
    assert lineage.height == 1
    assert lineage["spec_hash"][0] == feature_spec_hash()
    recorded_versions = json.loads(lineage["silver_versions_json"][0])
    assert recorded_versions == report.silver_versions


@pytest.mark.integration
def test_feature_signal_separates_pre_churn_from_healthy(tmp_path: Path) -> None:
    """Pre-churn training rows must exhibit measurably stronger decay and ticket stress."""
    settings = _build_silver_env(tmp_path, num_tenants=120, num_days=65, seed=9, scale_events=0.35)
    report = FeatureStoreBuilder(settings).build(warmup_days=30, horizon_days=14)
    assert report.positive_labels >= 20

    train = read_delta(settings.gold_dir / "training_dataset")
    by_label = (
        train.group_by("churn_within_horizon")
        .agg(
            pl.col("events_ratio_7d_vs_30d").mean().alias("mean_decay_ratio"),
            pl.col("high_sev_tickets_14d").mean().alias("mean_high_sev_tickets"),
            pl.col("error_rate_7d").mean().alias("mean_error_rate_7d"),
        )
        .sort("churn_within_horizon")
    )
    healthy = by_label.filter(pl.col("churn_within_horizon") == 0)
    churning = by_label.filter(pl.col("churn_within_horizon") == 1)

    assert float(churning["mean_decay_ratio"][0]) < float(healthy["mean_decay_ratio"][0]) * 0.94
    assert float(churning["mean_high_sev_tickets"][0]) > float(healthy["mean_high_sev_tickets"][0])
    assert float(churning["mean_error_rate_7d"][0]) > float(healthy["mean_error_rate_7d"][0])
