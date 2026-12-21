"""Typed configuration, fault-ledger, and manifest schemas for the simulator."""

from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

ProfileName = Literal["baseline", "chaos", "drift", "schema_evolution"]

INDUSTRY_SEGMENTS: tuple[str, ...] = (
    "power_generation",
    "grid_infrastructure",
    "renewables",
    "industrial_manufacturing",
    "civil_engineering",
)

REGIONS: tuple[str, ...] = (
    "us_midwest",
    "us_east",
    "us_west",
    "eu_central",
    "uk",
)

EMPLOYEE_BANDS: tuple[str, ...] = (
    "50-249",
    "250-999",
    "1000-4999",
    "5000+",
)

PLAN_TIERS: dict[str, dict[str, int | float]] = {
    "starter": {"base_seats": 10, "seat_price_usd": 140.0, "base_daily_events": 18},
    "growth": {"base_seats": 35, "seat_price_usd": 125.0, "base_daily_events": 55},
    "enterprise": {"base_seats": 120, "seat_price_usd": 110.0, "base_daily_events": 145},
}

TELEMETRY_MODULES: tuple[str, ...] = (
    "grid_sim",
    "load_forecast",
    "cad_sync",
    "api_export",
    "report_builder",
)

MODULE_ACTIONS: dict[str, tuple[str, ...]] = {
    "grid_sim": ("run_power_flow", "contingency_check", "validate_topology"),
    "load_forecast": ("train_horizon", "export_curve", "scenario_compare"),
    "cad_sync": ("push_revision", "diff_schematic", "validate_bom"),
    "api_export": ("fetch_timeseries", "bulk_parquet_pull", "webhook_dispatch"),
    "report_builder": ("render_compliance_pdf", "publish_dashboard", "share_snapshot"),
}

TICKET_CATEGORIES: tuple[str, ...] = (
    "performance",
    "data_connector",
    "billing",
    "auth_sso",
    "bug",
)


class SimulationConfig(BaseModel):
    """Parameters governing a deterministic telemetry simulation run."""

    num_tenants: int = Field(default=150, ge=10, le=50_000)
    num_days: int = Field(default=60, ge=7, le=730)
    start_date: date = Field(default=date(2026, 1, 1))
    seed: int = Field(default=42, ge=0)
    profile: ProfileName = Field(default="baseline")
    output_dir: Path = Field(default=Path("data/landing"))
    scale_events: float = Field(
        default=1.0,
        gt=0.05,
        le=10.0,
        description="Multiplier on per-tenant daily telemetry volume (handy for fast tests).",
    )


class FaultLedger(BaseModel):
    """Exact ground-truth counts of injected data quality faults."""

    duplicate_telemetry_events: int = 0
    null_tenant_ids: int = 0
    negative_durations: int = 0
    orphan_tenant_ids: int = 0
    late_arriving_events: int = 0

    @property
    def total_faults(self) -> int:
        return (
            self.duplicate_telemetry_events
            + self.null_tenant_ids
            + self.negative_durations
            + self.orphan_tenant_ids
            + self.late_arriving_events
        )


class FeedSummary(BaseModel):
    """Per-feed row and partition statistics."""

    rows: int
    partitions: int
    columns: list[str]


class SimulationManifest(BaseModel):
    """Auditable manifest emitted at the end of every simulation run."""

    schema_version: str = "1.0.0"
    seed: int
    profile: ProfileName
    start_date: date
    end_date: date
    num_days: int
    num_tenants: int
    churned_tenants: int
    churn_rate: float
    drift_start_day: int | None = None
    schema_evolution_day: int | None = None
    injected_faults: FaultLedger
    feeds: dict[str, FeedSummary]
