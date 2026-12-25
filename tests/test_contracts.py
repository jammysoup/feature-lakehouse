"""Unit tests for declarative TableContract and SchemaDriftClassifier."""

from __future__ import annotations

from datetime import UTC, datetime

import polars as pl
import pytest

from feature_lakehouse.storage.contracts import (
    BRONZE_CONTRACTS,
    DriftSeverity,
    SchemaDriftError,
    classify_schema_drift,
    enforce_schema_policy,
)


def _valid_tenants_df() -> pl.DataFrame:
    return pl.DataFrame(
        [
            {
                "tenant_id": "ten_00001",
                "org_name": "Apex Power",
                "industry_segment": "power_generation",
                "region": "us_midwest",
                "employee_band": "1000-4999",
                "account_executive_id": "ae_01",
                "created_at": datetime(2026, 1, 1, tzinfo=UTC),
            }
        ]
    )


def test_no_drift_on_matching_contract() -> None:
    df = _valid_tenants_df()
    report = classify_schema_drift(df, BRONZE_CONTRACTS["tenants"])
    assert report.severity == DriftSeverity.NONE
    assert not report.has_drift
    enforce_schema_policy(report, "strict")
    enforce_schema_policy(report, "allow_additive")


def test_additive_drift_allowed_or_blocked_by_policy() -> None:
    df = _valid_tenants_df().with_columns(pl.lit("tier_1").alias("strategic_segment"))
    report = classify_schema_drift(df, BRONZE_CONTRACTS["tenants"])
    assert report.severity == DriftSeverity.ADDITIVE
    assert report.added_columns == ["strategic_segment"]

    enforce_schema_policy(report, "allow_additive")
    with pytest.raises(SchemaDriftError, match="strict"):
        enforce_schema_policy(report, "strict")


def test_breaking_drift_on_missing_column() -> None:
    df = _valid_tenants_df().drop("region")
    report = classify_schema_drift(df, BRONZE_CONTRACTS["tenants"])
    assert report.severity == DriftSeverity.BREAKING
    assert report.missing_columns == ["region"]

    with pytest.raises(SchemaDriftError, match="missing="):
        enforce_schema_policy(report, "allow_additive")


def test_breaking_drift_on_incompatible_type() -> None:
    df = _valid_tenants_df().with_columns(pl.lit(12345).alias("region"))
    report = classify_schema_drift(df, BRONZE_CONTRACTS["tenants"])
    assert report.severity == DriftSeverity.BREAKING
    assert len(report.type_changes) == 1
    assert report.type_changes[0].column == "region"

    with pytest.raises(SchemaDriftError, match="type_changes="):
        enforce_schema_policy(report, "allow_additive")
