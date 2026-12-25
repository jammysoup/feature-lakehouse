"""Declarative table contracts and schema drift classification."""

from __future__ import annotations

from enum import StrEnum
from typing import Literal

import polars as pl
from pydantic import BaseModel, Field

SchemaPolicy = Literal["allow_additive", "strict"]


class DriftSeverity(StrEnum):
    """Classification of schema drift relative to a versioned table contract."""

    NONE = "none"
    ADDITIVE = "additive"
    BREAKING = "breaking"


class ColumnSpec(BaseModel):
    """Expected logical column definition inside a TableContract."""

    name: str
    dtype_family: Literal["string", "int", "float", "bool", "datetime", "date"]
    required: bool = True


class TableContract(BaseModel):
    """Versioned schema contract for a lakehouse table."""

    table_name: str
    version: str = "1.0.0"
    primary_key: list[str]
    columns: list[ColumnSpec]

    def column_map(self) -> dict[str, ColumnSpec]:
        return {c.name: c for c in self.columns}


class TypeChange(BaseModel):
    """Represents an incompatible column type change."""

    column: str
    expected_family: str
    observed_dtype: str


class SchemaDriftReport(BaseModel):
    """Structured outcome of comparing an incoming DataFrame schema against a contract."""

    table_name: str
    contract_version: str
    severity: DriftSeverity
    missing_columns: list[str] = Field(default_factory=list)
    added_columns: list[str] = Field(default_factory=list)
    type_changes: list[TypeChange] = Field(default_factory=list)

    @property
    def has_drift(self) -> bool:
        return self.severity != DriftSeverity.NONE


class SchemaDriftError(RuntimeError):
    """Raised when observed schema drift violates the configured enforcement policy."""

    def __init__(self, report: SchemaDriftReport, policy: SchemaPolicy) -> None:
        self.report = report
        self.policy = policy
        parts: list[str] = []
        if report.missing_columns:
            parts.append(f"missing={report.missing_columns}")
        if report.type_changes:
            changes = [
                f"{tc.column}({tc.expected_family}!={tc.observed_dtype})"
                for tc in report.type_changes
            ]
            parts.append(f"type_changes={changes}")
        if report.added_columns:
            parts.append(f"added={report.added_columns}")
        detail = ", ".join(parts) or "unknown drift"
        super().__init__(
            f"Schema drift policy '{policy}' rejected table '{report.table_name}' "
            f"(severity={report.severity.value}): {detail}"
        )


def _dtype_matches_family(dtype: pl.DataType, family: str) -> bool:
    if family == "string":
        return dtype in (pl.String, pl.Utf8, pl.Categorical)
    if family == "int":
        return dtype.is_integer()
    if family == "float":
        return dtype.is_float() or dtype.is_integer()
    if family == "bool":
        return dtype == pl.Boolean
    if family == "datetime":
        return isinstance(dtype, pl.Datetime)
    if family == "date":
        return dtype == pl.Date
    return False  # pragma: no cover


def classify_schema_drift(
    df: pl.DataFrame,
    contract: TableContract,
    *,
    ignore_columns: set[str] | None = None,
) -> SchemaDriftReport:
    """Compare an incoming DataFrame's schema against a versioned TableContract.

    Classification rules:
    - Missing required column or incompatible dtype family -> ``BREAKING``
    - Only unexpected new columns present -> ``ADDITIVE``
    - Exact match on expected columns and families -> ``NONE``
    """
    ignored = ignore_columns or set()
    observed = {k: v for k, v in df.schema.items() if k not in ignored}
    expected = contract.column_map()

    missing: list[str] = []
    type_changes: list[TypeChange] = []

    for col_name, spec in expected.items():
        if col_name not in observed:
            if spec.required:
                missing.append(col_name)
            continue
        obs_dtype = observed[col_name]
        # All-null columns in a sparse batch may infer as pl.Null; allow for nullable fields
        if obs_dtype == pl.Null:
            continue
        if not _dtype_matches_family(obs_dtype, spec.dtype_family):
            type_changes.append(
                TypeChange(
                    column=col_name,
                    expected_family=spec.dtype_family,
                    observed_dtype=str(obs_dtype),
                )
            )

    added = sorted(col for col in observed if col not in expected)

    if missing or type_changes:
        severity = DriftSeverity.BREAKING
    elif added:
        severity = DriftSeverity.ADDITIVE
    else:
        severity = DriftSeverity.NONE

    return SchemaDriftReport(
        table_name=contract.table_name,
        contract_version=contract.version,
        severity=severity,
        missing_columns=sorted(missing),
        added_columns=added,
        type_changes=type_changes,
    )


def enforce_schema_policy(report: SchemaDriftReport, policy: SchemaPolicy) -> None:
    """Raise SchemaDriftError if the drift report violates ``policy``."""
    if report.severity == DriftSeverity.BREAKING:
        raise SchemaDriftError(report, policy)
    if policy == "strict" and report.severity == DriftSeverity.ADDITIVE:
        raise SchemaDriftError(report, policy)


BRONZE_CONTRACTS: dict[str, TableContract] = {
    "tenants": TableContract(
        table_name="tenants",
        primary_key=["tenant_id"],
        columns=[
            ColumnSpec(name="tenant_id", dtype_family="string"),
            ColumnSpec(name="org_name", dtype_family="string"),
            ColumnSpec(name="industry_segment", dtype_family="string"),
            ColumnSpec(name="region", dtype_family="string"),
            ColumnSpec(name="employee_band", dtype_family="string"),
            ColumnSpec(name="account_executive_id", dtype_family="string"),
            ColumnSpec(name="created_at", dtype_family="datetime"),
        ],
    ),
    "subscription_events": TableContract(
        table_name="subscription_events",
        primary_key=["event_id"],
        columns=[
            ColumnSpec(name="event_id", dtype_family="string"),
            ColumnSpec(name="tenant_id", dtype_family="string"),
            ColumnSpec(name="event_ts", dtype_family="datetime"),
            ColumnSpec(name="plan_tier", dtype_family="string"),
            ColumnSpec(name="contracted_seats", dtype_family="int"),
            ColumnSpec(name="mrr_usd", dtype_family="float"),
            ColumnSpec(name="billing_cycle", dtype_family="string"),
            ColumnSpec(name="event_type", dtype_family="string"),
        ],
    ),
    "telemetry_events": TableContract(
        table_name="telemetry_events",
        primary_key=["event_id"],
        columns=[
            ColumnSpec(name="event_id", dtype_family="string"),
            ColumnSpec(name="tenant_id", dtype_family="string"),
            ColumnSpec(name="user_id", dtype_family="string"),
            ColumnSpec(name="event_ts", dtype_family="datetime"),
            ColumnSpec(name="module", dtype_family="string"),
            ColumnSpec(name="action", dtype_family="string"),
            ColumnSpec(name="duration_ms", dtype_family="int"),
            ColumnSpec(name="compute_units", dtype_family="float"),
            ColumnSpec(name="status_code", dtype_family="int"),
            ColumnSpec(name="client_version", dtype_family="string"),
        ],
    ),
    "support_tickets": TableContract(
        table_name="support_tickets",
        primary_key=["ticket_id"],
        columns=[
            ColumnSpec(name="ticket_id", dtype_family="string"),
            ColumnSpec(name="tenant_id", dtype_family="string"),
            ColumnSpec(name="created_at", dtype_family="datetime"),
            ColumnSpec(name="resolved_at", dtype_family="datetime"),
            ColumnSpec(name="severity", dtype_family="string"),
            ColumnSpec(name="category", dtype_family="string"),
            ColumnSpec(name="csat_score", dtype_family="int"),
            ColumnSpec(name="is_escalated", dtype_family="bool"),
        ],
    ),
    "invoices": TableContract(
        table_name="invoices",
        primary_key=["invoice_id"],
        columns=[
            ColumnSpec(name="invoice_id", dtype_family="string"),
            ColumnSpec(name="tenant_id", dtype_family="string"),
            ColumnSpec(name="issued_at", dtype_family="datetime"),
            ColumnSpec(name="due_at", dtype_family="datetime"),
            ColumnSpec(name="paid_at", dtype_family="datetime"),
            ColumnSpec(name="amount_usd", dtype_family="float"),
            ColumnSpec(name="payment_status", dtype_family="string"),
        ],
    ),
}
