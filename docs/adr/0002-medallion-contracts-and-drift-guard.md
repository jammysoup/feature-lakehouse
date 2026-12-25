# ADR-0002: Medallion Contracts, Quarantine Routing, SCD Type 2 & SQL View Drift Guard

- **Status:** Accepted
- **Date:** 2026-12-25

## Context

In multi-environment lakehouse platforms (`sandbox → dev → test → uat → prod`), silent regressions rarely come from syntax errors—they come from **untracked drift**:
1. **Upstream schema drift** (unexpected new columns, dropped fields, or widened/incompatible types).
2. **Silent data loss during cleaning** (filtering out bad records with `.filter(...)` makes quality issues invisible to operators and downstream consumers).
3. **Mutable dimension overwrites** (overwriting subscription tier/MRR destroys historical state and causes feature leakage in ML models).
4. **Un-gittable SQL views** (reporting/serving views edited directly in a SQL analytics endpoint drift silently across environments).

## Decision

We implement four interlocking guarantees in Milestone 2:

1. **Declarative Table Contracts & Schema Drift Classification (`storage/contracts.py`):**
   - Every Bronze feed is validated against a typed `TableContract` before write.
   - Schema changes are classified into `NONE`, `ADDITIVE` (new columns), or `BREAKING` (missing required columns or incompatible types).
   - Pipelines run under an explicit `schema_policy`: `allow_additive` (permits Delta `schema_mode="merge"` while logging the additive drift event to `observability/schema_drift_log`) or `strict` (fails fast on any drift, ideal for PR gates).

2. **Lossless Quarantine Dead-Letter Tables (`storage/medallion.py`):**
   - Invalid telemetry records (`duplicate_event_id`, `null_tenant_id`, `negative_duration_ms`, `orphan_tenant_id`) are **never dropped**. They are routed to `silver/quarantine_telemetry` with structured failure reason codes, `_batch_id`, and `_quarantined_at`.
   - Valid late-arriving records (`UTC event_ts date < _source_dt`) are preserved in Silver and explicitly tagged with `is_late_arrival = true` so downstream analytics can audit arrival latency without losing data.

3. **SCD Type 2 Subscription Dimension (`silver/dim_subscriptions_scd2`):**
   - Every tenant's subscription history (`snapshot_active`, `upgraded`, `downgraded`, `churned`) is materialized as non-overlapping `[valid_from, valid_to)` intervals with `is_current` and `version_num`, guaranteeing leakage-free point-in-time (`ASOF`) joins in Milestone 3.

4. **AST-Normalized SQL View Drift Guard (`drift/view_guard.py`):**
   - Serving SQL views live as versioned `.sql` files in `sql_views/`.
   - Using `sqlglot`, both Git definitions and live catalog definitions are parsed into canonical SQL ASTs before hashing/diffing—eliminating false positives from whitespace, comments, or casing differences while immediately catching semantic portal edits (`DRIFTED`), un-deployed views (`MISSING`), and ad-hoc views (`ORPHANED`).
   - Views are deployed in topological dependency order through a minimal `ViewCatalogAdapter` protocol (implemented locally for DuckDB over Delta Lake, and trivially portable to a Microsoft Fabric SQL Analytics Endpoint via `pyodbc` + Entra ID token).

## Consequences

### Positive
- **100% auditability:** Every ingested row is accounted for (`silver_valid + quarantined == bronze_rows`), and every run emits metrics to `observability/pipeline_runs`.
- **Portable enterprise patterns:** Both the schema-drift classifier and the `ViewCatalogAdapter` interface decouple core governance logic from local storage so the same code can run in scheduled cloud/Fabric observability notebooks.

### Trade-offs
- **Slightly more storage metadata:** Maintaining Bronze append-only tables, quarantine tables, and observability audit logs increases disk footprint slightly in exchange for full lineage, replayability, and incident diagnostics.
