# feature-lakehouse

A **local-first Medallion Lakehouse, Point-in-Time Feature Store, and Drift-Driven ML Platform** modeled around **B2B Engineering SaaS Product Telemetry & Churn Prevention**.

Built to demonstrate enterprise lakehouse & ML-platform engineering—**Delta Lake, DuckDB, Polars, Prefect, Pandera, LightGBM, MLflow, and FastAPI**—with **\$0 cloud cost**, zero JVM setup, and 100% reproducibility in CI.

---

## Why This Project Exists

Most data engineering portfolios stop at loading a static CSV into a database, and most data science notebooks assume clean, leakage-free data magically exists. In real B2B SaaS engineering organizations, the hardest problems sit right at the boundary between the two:

1. **Multi-source telemetry is messy:** Product usage events, subscription plan changes, support tickets, and billing invoices arrive with duplicates, late records, schema drift, and corrupt payloads.
2. **Feature leakage silently ruins models:** Joining current subscription tier or future support volume onto historical snapshots leaks target information unless you enforce **SCD Type 2 history** and **point-in-time (`ASOF`) joins**.
3. **Models decay quietly in production:** Without automated statistical drift monitoring (PSI / KS-tests) wired into orchestration, model quality degrades long before anyone notices.

`feature-lakehouse` solves these end-to-end in a single reproducible Python codebase.

---

## Architecture

```mermaid
flowchart LR
    SIM["Deterministic Telemetry & Chaos/Drift Simulator"] --> LAND["Partitioned Landing Zone (Parquet)"]
    LAND --> BRZ["Bronze Layer (Delta Lake Append-Only)"]
    BRZ --> VAL{"Pandera Data Contracts"}
    VAL -->|Valid| SLV["Silver Layer (Delta Lake + SCD Type 2)"]
    VAL -->|Invalid| QRT["Quarantine Table (Structured Error Taxonomy)"]
    SLV --> GLD["Gold & Point-in-Time Feature Store (DuckDB + Polars)"]
    GLD -->|"ASOF Join + Delta Version Pin"| TRN["ML Training (LightGBM + SHAP + MLflow)"]
    GLD -->|"Latest Tenant Sync"| ONL["Online Feature Store (SQLite)"]
    SLV --> DRF["Drift Engine (PSI / KS / Volume Anomalies)"]
    DRF -->|"Drift > Threshold"| ORCH["Prefect Self-Healing & Retraining Flow"]
    ORCH --> TRN
    TRN -->|"Champion / Challenger Gate"| API["FastAPI Risk-Enrichment API & Dashboard"]
    ONL --> API
    API -->|"Shadow Predictions Feedback"| BRZ
```

---

## Domain: B2B Engineering SaaS Telemetry

The simulator models an enterprise cloud engineering platform used by energy, power-grid, renewables, industrial, and infrastructure firms across **5 interconnected raw feeds**:

| Feed | Grain | Real-World DE / DS Purpose |
| :--- | :--- | :--- |
| `tenants` | 1 row / organization | Firmographics (`industry_segment`, `region`, `employee_band`, `account_executive_id`) |
| `subscription_events` | Lifecycle event | Plan upgrades, downgrades, renewals, and churn — drives **SCD Type 2** ARR/plan history |
| `telemetry_events` | Product usage event | High-volume usage across modules (`grid_sim`, `load_forecast`, `cad_sync`, `api_export`, `report_builder`), weekday seasonality, latency, compute units, and **pre-churn behavioral decay** |
| `support_tickets` | Support case | Severity (`P1`–`P4`), resolution latency, escalations, and CSAT drops correlated with churn risk |
| `invoices` | Monthly/annual invoice | Billing history (`paid`, `past_due`, `failed`, `void`) providing financial stress signals |

### Simulation Profiles
- `baseline`: Clean-ish steady-state SaaS telemetry (~1% organic imperfections for realistic downstream handling).
- `chaos`: Injects exact, audited counts of **duplicate IDs, null keys, negative durations, orphan foreign keys, corrupt timestamps, and late-arriving events** into `manifest.json` so Silver quality gates can be verified against ground truth.
- `drift`: Introduces realistic **covariate & concept drift** after a configurable cutoff day (latency degradation, API export drop-off, P1 ticket surge, and shifted churn mechanics).
- `schema_evolution`: Adds new telemetry columns (`edge_pop`, `gpu_accelerated`) in later batches to validate Delta schema evolution vs. strict contract checks.

---

## Quickstart

### Prerequisites
- Python 3.11+
- [`uv`](https://docs.astral.sh/uv/)

### Install & Run

```bash
# Install dependencies (including dev tools)
uv sync --extra dev

# Inspect project configuration & milestone readiness
uv run lakehouse info

# Generate 60 days of deterministic B2B telemetry with chaos fault injection
uv run lakehouse simulate --days 60 --tenants 150 --profile chaos --seed 42

# Inspect generated landing partitions with DuckDB
uv run lakehouse inspect

# Ingest into append-only Bronze Delta tables (with schema-drift classification)
uv run lakehouse ingest --schema-policy allow_additive

# Build clean Silver Delta tables, lossless Quarantine table, and SCD Type 2 history
uv run lakehouse transform

# Deploy Git-versioned SQL views in topological order & verify zero AST drift
uv run lakehouse views deploy
uv run lakehouse views audit --fail-on-drift

# Build Gold daily KPIs, leakage-free Point-in-Time features & right-censored training set
uv run lakehouse features catalog
uv run lakehouse features build --warmup-days 7 --horizon-days 14

# Materialize latest features to SQLite WAL online store & prove < 1e-9 offline/online parity
uv run lakehouse online sync
uv run lakehouse online verify-parity --fail-on-mismatch

# Train embargoed temporal churn model, register Champion, and rank ARR at risk
uv run lakehouse ml train
uv run lakehouse ml models
uv run lakehouse ml top-risk --limit 10

# Run lint, strict mypy, and pytest suite
make check
```

---

## Project Roadmap

| Milestone | Scope | Status |
| :--- | :--- | :--- |
| **M1** | Foundation, `uv` packaging, CI, ADR-001, deterministic multi-entity telemetry + chaos/drift simulator, DuckDB CLI inspector | **Done** |
| **M2** | Bronze/Silver Delta Lake Medallion layer, declarative contracts & Schema Drift Classifier, lossless Quarantine routing, SCD Type 2 subscription history, `sqlglot` AST-normalized SQL View Drift Guard | **Done** |
| **M3** | Gold daily KPIs, declarative Feature Registry (`spec_hash`), leakage-free Point-in-Time (`ASOF`) Feature Store with Delta time-travel pinning, right-censored training dataset & future-mutation anti-leakage tests | **Done** |
| **M4** | SQLite WAL Online Feature Store materialization, sub-millisecond single/batch lookups & automated offline/online parity verification gate (`< 1e-9`) | **Done** |
| **M5** | Embargoed temporal HistGradientBoosting churn model, ARR-at-risk evaluation, per-tenant reason codes, Lakehouse-native Champion/Challenger Delta Registry & inference spec-hash guard | **Done** |
| **M6** | Statistical Drift Engine (PSI / KS / volume anomalies) + Prefect self-healing & conditional retraining flows | Planned |
| **M7** | FastAPI CRM/CSM risk-enrichment API, shadow scoring loop, interactive `/dashboard` UI, Docker packaging | Planned |

---

## Architecture Decision Records

See [`docs/adr/`](./docs/adr/README.md) for documented design decisions and trade-offs.
