"""Declarative Feature Registry with canonical spec hashing for ML lineage."""

from __future__ import annotations

import hashlib
import json
from enum import StrEnum
from typing import Literal

from pydantic import BaseModel

FEATURE_SPEC_VERSION = "1.0.0"


class FeatureGroup(StrEnum):
    """Logical domain grouping for tenant-level point-in-time features."""

    SUBSCRIPTION = "subscription"
    TELEMETRY_ENGAGEMENT = "telemetry_engagement"
    TELEMETRY_RELIABILITY = "telemetry_reliability"
    SUPPORT = "support"
    BILLING = "billing"


class FeatureDefinition(BaseModel):
    """Metadata describing one point-in-time feature column."""

    name: str
    group: FeatureGroup
    window: str
    dtype: Literal["int64", "float64", "string"]
    description: str


FEATURE_DEFINITIONS: tuple[FeatureDefinition, ...] = (
    # Subscription & Firmographic (SCD Type 2 ASOF state)
    FeatureDefinition(
        name="plan_tier",
        group=FeatureGroup.SUBSCRIPTION,
        window="as_of",
        dtype="string",
        description="Active subscription tier (starter/growth/enterprise) from SCD2 as of cutoff.",
    ),
    FeatureDefinition(
        name="billing_cycle",
        group=FeatureGroup.SUBSCRIPTION,
        window="as_of",
        dtype="string",
        description="Subscription billing cadence (monthly/annual) as of cutoff.",
    ),
    FeatureDefinition(
        name="industry_segment",
        group=FeatureGroup.SUBSCRIPTION,
        window="static",
        dtype="string",
        description="Engineering vertical segment of the tenant organization.",
    ),
    FeatureDefinition(
        name="contracted_seats",
        group=FeatureGroup.SUBSCRIPTION,
        window="as_of",
        dtype="int64",
        description="Contracted seats active as of cutoff timestamp.",
    ),
    FeatureDefinition(
        name="mrr_usd",
        group=FeatureGroup.SUBSCRIPTION,
        window="as_of",
        dtype="float64",
        description="Monthly recurring revenue (USD) active as of cutoff timestamp.",
    ),
    FeatureDefinition(
        name="subscription_version_num",
        group=FeatureGroup.SUBSCRIPTION,
        window="as_of",
        dtype="int64",
        description="Number of SCD2 plan versions experienced up to cutoff.",
    ),
    FeatureDefinition(
        name="tenure_days",
        group=FeatureGroup.SUBSCRIPTION,
        window="as_of",
        dtype="int64",
        description="Days elapsed between tenant creation date and as_of_date.",
    ),
    # Product Telemetry Engagement & Decay Velocity
    FeatureDefinition(
        name="events_7d",
        group=FeatureGroup.TELEMETRY_ENGAGEMENT,
        window="7d",
        dtype="int64",
        description="Clean telemetry events in [as_of_date - 7d, as_of_date).",
    ),
    FeatureDefinition(
        name="events_30d",
        group=FeatureGroup.TELEMETRY_ENGAGEMENT,
        window="30d",
        dtype="int64",
        description="Clean telemetry events in [as_of_date - 30d, as_of_date).",
    ),
    FeatureDefinition(
        name="events_ratio_7d_vs_30d",
        group=FeatureGroup.TELEMETRY_ENGAGEMENT,
        window="7d/30d",
        dtype="float64",
        description="Daily rate ratio (events_7d/7) / (events_30d/30 + 0.1); captures usage decay.",
    ),
    FeatureDefinition(
        name="active_users_7d",
        group=FeatureGroup.TELEMETRY_ENGAGEMENT,
        window="7d",
        dtype="int64",
        description="Distinct active users in the trailing 7 days prior to cutoff.",
    ),
    FeatureDefinition(
        name="active_users_30d",
        group=FeatureGroup.TELEMETRY_ENGAGEMENT,
        window="30d",
        dtype="int64",
        description="Distinct active users in the trailing 30 days prior to cutoff.",
    ),
    FeatureDefinition(
        name="seat_utilization_7d",
        group=FeatureGroup.TELEMETRY_ENGAGEMENT,
        window="7d",
        dtype="float64",
        description="Fraction of contracted seats active in the trailing 7 days.",
    ),
    FeatureDefinition(
        name="compute_units_7d",
        group=FeatureGroup.TELEMETRY_ENGAGEMENT,
        window="7d",
        dtype="float64",
        description="Total engineering compute units consumed over trailing 7 days.",
    ),
    FeatureDefinition(
        name="api_export_share_7d",
        group=FeatureGroup.TELEMETRY_ENGAGEMENT,
        window="7d",
        dtype="float64",
        description="Share of trailing 7-day events coming from api_export module.",
    ),
    FeatureDefinition(
        name="days_since_last_event",
        group=FeatureGroup.TELEMETRY_ENGAGEMENT,
        window="30d",
        dtype="int64",
        description="Days since last observed telemetry event prior to cutoff (30 if none).",
    ),
    # Product Telemetry Reliability & Friction
    FeatureDefinition(
        name="p95_duration_ms_7d",
        group=FeatureGroup.TELEMETRY_RELIABILITY,
        window="7d",
        dtype="float64",
        description="95th percentile request duration (ms) over trailing 7 days.",
    ),
    FeatureDefinition(
        name="p95_duration_ms_30d",
        group=FeatureGroup.TELEMETRY_RELIABILITY,
        window="30d",
        dtype="float64",
        description="95th percentile request duration (ms) over trailing 30 days.",
    ),
    FeatureDefinition(
        name="latency_ratio_7d_vs_30d",
        group=FeatureGroup.TELEMETRY_RELIABILITY,
        window="7d/30d",
        dtype="float64",
        description="Ratio of 7-day p95 latency to 30-day p95 latency; highlights degradation.",
    ),
    FeatureDefinition(
        name="error_rate_7d",
        group=FeatureGroup.TELEMETRY_RELIABILITY,
        window="7d",
        dtype="float64",
        description="HTTP 4xx/5xx telemetry error rate over trailing 7 days.",
    ),
    FeatureDefinition(
        name="error_rate_30d",
        group=FeatureGroup.TELEMETRY_RELIABILITY,
        window="30d",
        dtype="float64",
        description="HTTP 4xx/5xx telemetry error rate over trailing 30 days.",
    ),
    # Support Tickets (Strict Point-in-Time Openness & Resolution Cutoff)
    FeatureDefinition(
        name="tickets_14d",
        group=FeatureGroup.SUPPORT,
        window="14d",
        dtype="int64",
        description="Support tickets opened in [as_of_ts - 14d, as_of_ts).",
    ),
    FeatureDefinition(
        name="tickets_30d",
        group=FeatureGroup.SUPPORT,
        window="30d",
        dtype="int64",
        description="Support tickets opened in [as_of_ts - 30d, as_of_ts).",
    ),
    FeatureDefinition(
        name="high_sev_tickets_14d",
        group=FeatureGroup.SUPPORT,
        window="14d",
        dtype="int64",
        description="P1/P2 severity tickets opened in trailing 14 days prior to cutoff.",
    ),
    FeatureDefinition(
        name="escalated_tickets_30d",
        group=FeatureGroup.SUPPORT,
        window="30d",
        dtype="int64",
        description="Escalated tickets opened in trailing 30 days prior to cutoff.",
    ),
    FeatureDefinition(
        name="open_tickets_as_of",
        group=FeatureGroup.SUPPORT,
        window="as_of",
        dtype="int64",
        description="Tickets created before cutoff and still unresolved at cutoff timestamp.",
    ),
    FeatureDefinition(
        name="avg_csat_30d",
        group=FeatureGroup.SUPPORT,
        window="30d",
        dtype="float64",
        description="Mean CSAT of tickets resolved strictly before cutoff in trailing 30d.",
    ),
    # Billing & Delinquency Signals
    FeatureDefinition(
        name="invoices_60d",
        group=FeatureGroup.BILLING,
        window="60d",
        dtype="int64",
        description="Invoices issued in [as_of_ts - 60d, as_of_ts).",
    ),
    FeatureDefinition(
        name="delinquent_invoices_60d",
        group=FeatureGroup.BILLING,
        window="60d",
        dtype="int64",
        description="Trailing 60d invoices that are unpaid past due_at at cutoff.",
    ),
)


def feature_columns() -> list[str]:
    """Return ordered list of registered point-in-time feature column names."""
    return [f.name for f in FEATURE_DEFINITIONS]


def feature_spec_hash() -> str:
    """Deterministic SHA-256 prefix over the declarative feature registry."""
    payload = {
        "spec_version": FEATURE_SPEC_VERSION,
        "features": [f.model_dump(mode="json") for f in FEATURE_DEFINITIONS],
    }
    encoded = json.dumps(payload, sort_keys=True).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()[:16]
