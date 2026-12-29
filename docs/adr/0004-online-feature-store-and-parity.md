# ADR-0004: SQLite WAL Online Feature Store & Offline/Online Parity Verification

- **Status:** Accepted
- **Date:** 2026-12-27

## Context

Offline ML training reads wide historical snapshots from columnar Delta Lake tables (`gold/tenant_feature_snapshots`), which are optimized for analytical scans—not single-tenant low-latency lookups. When serving live churn-risk predictions (e.g., an on-demand CSM/CRM risk-enrichment API triggered when a support ticket or renewal opens), scanning Delta Lake transaction logs and Parquet files per request adds avoidable latency and compute overhead.

At the same time, introducing a separate online serving store creates a notorious ML systems failure mode: **training-serving skew**, where online features silently diverge from offline training features due to stale syncs, churned tenants never being evicted, schema/spec version mismatches, or numeric serialization drift.

## Decision

We implement a lightweight, zero-daemon **Online Feature Store** (`src/feature_lakehouse/features/online_store.py`) backed by **SQLite in WAL (Write-Ahead Logging) mode** paired with an automated **Offline/Online Parity Verifier**:

1. **Atomic Snapshot Materialization:**
   - `OnlineFeatureStore.materialize_from_gold()` reads the latest (or specified) `as_of_date` slice from `gold/tenant_feature_snapshots`, records the exact `source_gold_version` and `spec_hash`, and replaces active tenant rows inside a single atomic SQLite transaction—preventing partial reads during sync and automatically evicting newly churned tenants.

2. **Sub-Millisecond Point & Batch Lookups:**
   - `get_features(tenant_id)` and `get_features_batch(tenant_ids)` perform primary-key B-tree lookups returning typed feature vectors along with exact lineage metadata (`as_of_date`, `spec_hash`, `source_gold_version`) and measured lookup latency.

3. **Automated Offline/Online Parity Gate (`verify_offline_online_parity`):**
   - Audits **every active tenant × every registered feature** against the offline Delta table, verifying:
     - `spec_hash` equality against the current `FEATURE_REGISTRY`,
     - zero missing or stale/extra online tenants,
     - exact string & integer equality, and
     - floating-point max absolute difference `<= 1e-9`.
   - Benchmarks p50/p95 online lookup latency and logs every audit to `observability/parity_audit_log` (Delta Lake).
   - Exposed via `lakehouse online verify-parity --fail-on-mismatch` (exit code 5 on skew) for CI/CD and post-sync quality gates.

## Consequences

### Positive
- **Zero external daemon required:** SQLite WAL runs out of the box locally and in GitHub Actions with sub-millisecond read latency, while preserving the exact online-store interface used with Redis/DynamoDB/Cosmos DB in cloud deployments.
- **Proven zero skew:** Training-serving parity is continuously verified rather than assumed.

### Trade-offs
- **Single-node write concurrency:** SQLite WAL handles concurrent reads smoothly but serializes writes—ideal for periodic batch materialization from Gold, whereas high-frequency streaming writes would swap in a distributed key-value store behind the same interface.
