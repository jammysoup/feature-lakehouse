# ADR-0001: Local-First Lakehouse Compute & Storage Stack

- **Status:** Accepted
- **Date:** 2026-12-20

## Context

Enterprise lakehouse platforms (Microsoft Fabric, Databricks, Snowflake) combine open table formats (Delta Lake / Iceberg), Medallion architectures, orchestration, and ML feature pipelines—but require paid organizational tenants that cannot be reproduced locally or verified in open-source CI pipelines.

We want `feature-lakehouse` to implement authentic production lakehouse patterns—ACID `MERGE`, time travel, SCD Type 2 history, quarantine tables, point-in-time (`ASOF`) feature joins, statistical drift monitoring, and online feature serving—while remaining 100% locally runnable with zero cloud billing and sub-minute CI execution.

## Decision

We standardize on a **JVM-free, Rust/C++-backed Python lakehouse stack**:

- **Storage Format:** Delta Lake (`deltalake` Rust bindings) over partitioned Parquet landing zones, preserving real transaction logs, schema enforcement/evolution, ACID `MERGE`, and time-travel version pinning.
- **Analytical & Feature Compute:** **DuckDB** (SQL engine for `ASOF` point-in-time joins, SCD Type 2 queries, and landing inspection) + **Polars** (vectorized DataFrame transformations and deterministic telemetry generation).
- **Orchestration & Serving:** **Prefect** (self-healing workflows and drift-triggered retraining) + **FastAPI** (low-latency online risk-enrichment API and observability dashboard).
- **ML & Validation:** **Pandera** (data contracts), **LightGBM** + **SHAP** (interpretable churn risk scoring), and **MLflow** (experiment tracking and champion/challenger promotion).
- **Packaging & Tooling:** `uv`, `Typer` + `Rich`, `ruff`, `mypy --strict`, and `pytest`.

## Consequences

### Positive
- **Zero infrastructure friction:** Anyone can clone the repo and execute the full Medallion + ML pipeline locally in seconds with no JVM tuning or cloud tenant setup.
- **Architectural parity:** Every design pattern (Delta transaction logs, Medallion separation, quarantine routing, SCD2, `ASOF` joins, offline/online feature parity) transfers 1:1 to Microsoft Fabric or Databricks Spark workloads.
- **Fast CI feedback:** Full unit, integration, anti-leakage, and CLI smoke tests execute cleanly inside standard GitHub Actions runners.

### Trade-offs
- **Single-node execution:** DuckDB and Polars optimize vertically (tens of millions of rows on a laptop) rather than horizontally across a distributed Spark cluster. Where distributed execution trade-offs matter, we keep SQL/Delta interfaces cleanly decoupled from engine-specific code.
