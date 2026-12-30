# ADR-0005: Embargoed Temporal ML Training, Reason Codes & Delta Model Registry

- **Status:** Accepted
- **Date:** 2026-12-28

## Context

Evaluating a churn model with a random train/test split leaks temporal patterns because the same tenant's adjacent daily snapshots appear in both splits. Even a naive chronological split leaks forward target windows if training snapshots within `horizon_days` of the test split share the exact same churn outcome.

Additionally, production ML systems require:
1. **Business-aligned evaluation** beyond accuracy (`PR-AUC`, `Brier Score`, `Precision/Recall@Top10%`, and **ARR-at-Risk captured**).
2. **Actionable per-tenant explanations** so Customer Success teams know *why* a tenant was flagged (e.g., usage decay vs. P1 support spikes vs. delinquent invoices).
3. **Full data-to-model lineage and safe promotion:** every model must link back to exact feature `spec_hash` and Delta table versions, and new models must only replace the active `champion` when they outperform on out-of-time holdout metrics.

## Decision

We implement `src/feature_lakehouse/ml/` around four core principles:

1. **Embargo-Aware Temporal Splitting:**
   - Training rows from `gold/training_dataset` are ordered strictly by `as_of_date`.
   - The chronological test holdout (`test_fraction`, default 25% of dates) is separated from the training split by an explicit **embargo gap** (default `min(embargo_days, available_gap)`), preventing overlapping churn-label horizons from bleeding across the split boundary.

2. **Histogram Gradient Boosting & Cohort-Baseline Reason Codes:**
   - Uses `scikit-learn`'s `HistGradientBoostingClassifier` (LightGBM-equivalent histogram GBDT in compiled Cython, zero external `libomp` runtime dependencies across macOS/Linux) with balanced class weighting and optional sigmoid probability calibration.
   - Persists training-cohort healthy baseline values (medians for numeric features, modes for categoricals) inside the model bundle so inference computes fast, deterministic **per-tenant perturbation reason codes** (`P(churn | x) - P(churn | x with feature_j = healthy_baseline)`) in milliseconds.

3. **Lakehouse-Native Delta Model Registry (`observability/model_registry`):**
   - Stores serialized model bundles under `data/models/<model_id>/` and records immutable run metadata, metrics, lineage (`spec_hash`, `gold_training_version`, `silver_versions_json`), and lifecycle status (`champion` / `challenger` / `archived`) in a Delta Lake table—queryable directly via DuckDB with zero external tracking daemon.
   - Automated **Champion/Challenger Gate:** promotes a newly trained challenger only if `challenger.pr_auc >= champion.pr_auc + min_improvement` (or when no champion exists yet / `--force-promote`).

4. **Inference-Time Spec-Hash Guard:**
   - `ChurnScorer` verifies `champion.spec_hash == online_record.spec_hash` on every prediction, failing fast instead of silently scoring mismatched feature schemas.

## Consequences

### Positive
- **Zero daemon overhead, full MLOps discipline:** Reproducible lineage, embargoed evaluation, explainability, and safe champion/challenger promotion run in seconds locally and in CI.
- **Direct handoff to M6 & M7:** Drift-triggered Prefect retraining (M6) and FastAPI `/predict` (M7) both call the exact same `ChurnTrainer`, `ModelRegistry`, and `ChurnScorer` APIs.
