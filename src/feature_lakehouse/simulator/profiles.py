"""Named simulation profiles modeling baseline, chaos, drift, and schema evolution."""

from __future__ import annotations

from dataclasses import dataclass

from feature_lakehouse.simulator.schemas import ProfileName


@dataclass(frozen=True, slots=True)
class SimulationProfile:
    """Behavioral, fault-injection, and drift parameters for a simulation regime."""

    name: ProfileName
    description: str
    base_churn_rate: float
    # Fault injection rates as a fraction of daily telemetry rows
    duplicate_rate: float = 0.002
    null_tenant_rate: float = 0.001
    negative_duration_rate: float = 0.001
    orphan_tenant_rate: float = 0.001
    late_arrival_rate: float = 0.005
    # Concept / covariate drift parameters
    enable_drift: bool = False
    drift_start_fraction: float = 0.60
    drift_latency_multiplier: float = 1.0
    drift_error_boost: float = 0.0
    drift_ticket_multiplier: float = 1.0
    drift_extra_churn_rate: float = 0.0
    # Schema evolution parameters
    enable_schema_evolution: bool = False
    schema_evolution_fraction: float = 0.55


PROFILES: dict[ProfileName, SimulationProfile] = {
    "baseline": SimulationProfile(
        name="baseline",
        description=(
            "Steady-state B2B engineering SaaS telemetry with realistic seasonality, "
            "organic churn decay (~8% over window), and mild (~1%) data imperfections."
        ),
        base_churn_rate=0.08,
        duplicate_rate=0.002,
        null_tenant_rate=0.001,
        negative_duration_rate=0.001,
        orphan_tenant_rate=0.001,
        late_arrival_rate=0.005,
    ),
    "chaos": SimulationProfile(
        name="chaos",
        description=(
            "Heavy data-engineering fault injection: duplicate event bursts, null keys, "
            "negative durations, orphan tenant FKs, and 3-7 day late-arriving records."
        ),
        base_churn_rate=0.09,
        duplicate_rate=0.030,
        null_tenant_rate=0.015,
        negative_duration_rate=0.015,
        orphan_tenant_rate=0.012,
        late_arrival_rate=0.040,
    ),
    "drift": SimulationProfile(
        name="drift",
        description=(
            "Covariate and concept drift starting at 60% of the window: 1.9x latency "
            "degradation, elevated 5xx error rates, P1 performance ticket surge, and "
            "an accelerated churn wave."
        ),
        base_churn_rate=0.07,
        duplicate_rate=0.003,
        null_tenant_rate=0.001,
        negative_duration_rate=0.001,
        orphan_tenant_rate=0.001,
        late_arrival_rate=0.008,
        enable_drift=True,
        drift_start_fraction=0.60,
        drift_latency_multiplier=1.9,
        drift_error_boost=0.06,
        drift_ticket_multiplier=2.4,
        drift_extra_churn_rate=0.07,
    ),
    "schema_evolution": SimulationProfile(
        name="schema_evolution",
        description=(
            "Baseline telemetry that introduces two new columns (edge_pop, gpu_accelerated) "
            "mid-window to test Delta schema evolution vs. strict contract validation."
        ),
        base_churn_rate=0.08,
        duplicate_rate=0.002,
        null_tenant_rate=0.001,
        negative_duration_rate=0.001,
        orphan_tenant_rate=0.001,
        late_arrival_rate=0.006,
        enable_schema_evolution=True,
        schema_evolution_fraction=0.55,
    ),
}


def get_profile(name: ProfileName) -> SimulationProfile:
    """Look up a registered simulation profile by name."""
    return PROFILES[name]
