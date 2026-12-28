# ADR-0003: Leakage-Free Point-in-Time Feature Store & Delta Time-Travel Pinning

- **Status:** Accepted
- **Date:** 2026-12-25

## Context

The most common failure mode in B2B churn and telemetry ML systems is **temporal data leakage**:
1. Joining current subscription state (`mrr_usd`, `plan_tier`) onto historical dates leaks post-churn or post-downgrade states back in time.
2. Computing `open_tickets` from `resolved_at IS NULL` leaks whether a ticket was eventually resolved *after* the observation date.
3. Computing `avg_csat` from all tickets created before `as_of_ts` leaks CSAT scores that were only submitted once the ticket resolved *after* `as_of_ts`.
4. Labeling recent snapshots within the churn prediction horizon (`as_of_date + horizon_days > max_date`) as `churn = 0` introduces **right-censoring bias** that underestimates churn risk.
5. Overwriting Silver tables without recording commit versions makes past ML training datasets impossible to reproduce.

## Decision

We implement a **Point-in-Time (`ASOF`) Feature Store** in `src/feature_lakehouse/features/` with four strict guarantees:

1. **Strict Causal Cutoff (`< as_of_ts`):**
   - Every feature snapshot `(tenant_id, as_of_date)` evaluates all inputs strictly prior to `as_of_ts = as_of_date 00:00:00 UTC`.
   - Subscription attributes are resolved against `silver/dim_subscriptions_scd2` using strict point-in-time validity (`valid_from <= as_of_ts AND (valid_to IS NULL OR as_of_ts < valid_to)`), excluding already-churned tenants.
   - Support ticket openness (`created_at < as_of_ts AND (resolved_at IS NULL OR resolved_at >= as_of_ts)`), CSAT (`resolved_at < as_of_ts`), and invoice delinquency (`due_at < as_of_ts AND (paid_at IS NULL OR paid_at >= as_of_ts)`) all evaluate strictly as of `as_of_ts`.
   - Verified mathematically by a **Future-Mutation Invariance test** that mutates all events at `timestamp >= as_of_ts` and asserts every feature column for `as_of_date` remains bit-for-bit unchanged.

2. **Explicit Right-Censoring in Training Labels:**
   - The supervised target `churn_within_horizon` (`1` if a `churned` event occurs in `(as_of_ts, as_of_ts + horizon_days]`) is only materialized for snapshots where `as_of_date + horizon_days <= max_observed_date`. Recent snapshots remain available in `gold/tenant_feature_snapshots` for live scoring but are excluded from `gold/training_dataset`.

3. **Delta Lake Time-Travel Version Pinning & Feature Spec Hashing:**
   - Every feature build hashes the canonical `FEATURE_REGISTRY` specification (`spec_hash`) and captures the exact Silver Delta commit versions (`tenants`, `telemetry_events`, `dim_subscriptions_scd2`, `support_tickets`, `invoices`) into `gold/feature_lineage_registry`.
   - Passing `pinned_versions` replays the exact historical Silver Delta commits via `DeltaTable(path, version=v)` for bit-for-bit reproducible ML datasets.

4. **Shared Computation Semantics for Online Parity (Milestone 4):**
   - All rolling telemetry, ticket, billing, and subscription features are expressed in deterministic DuckDB SQL over Silver snapshots so Milestone 4's online feature store materialization shares identical semantics and can be audited to `< 1e-9` parity.

## Consequences

### Positive
- **Zero temporal leakage:** Guaranteed by automated invariance tests in CI.
- **Bit-for-bit ML reproducibility:** Any trained model can trace back to `(spec_hash, silver_versions, gold_version)`.

### Trade-offs
- **Warm-up and horizon trimming:** Snapshots at the very end of a time window cannot be used for supervised training due to right-censoring, which reduces training row count slightly in exchange for unbiased probability calibration.
