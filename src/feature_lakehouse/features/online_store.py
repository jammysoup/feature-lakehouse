"""SQLite WAL-backed Online Feature Store and Offline/Online Parity Verifier."""

from __future__ import annotations

import json
import sqlite3
import time
from datetime import UTC, date, datetime
from pathlib import Path
from uuid import uuid4

import numpy as np
import polars as pl
from pydantic import BaseModel, Field

from feature_lakehouse.config import LakehouseSettings
from feature_lakehouse.features.registry import (
    FEATURE_DEFINITIONS,
    FEATURE_SPEC_VERSION,
    feature_columns,
    feature_spec_hash,
)
from feature_lakehouse.storage.delta import read_delta, table_version, write_delta

FeatureValue = int | float | str


class OnlineFeatureRecord(BaseModel):
    """Single tenant feature vector served from the online store."""

    tenant_id: str
    as_of_date: date
    as_of_ts: datetime
    spec_version: str
    spec_hash: str
    source_gold_version: int
    materialized_at: datetime
    features: dict[str, FeatureValue]
    lookup_latency_ms: float = 0.0


class MaterializationReport(BaseModel):
    """Summary emitted by OnlineFeatureStore.materialize_from_gold()."""

    sync_id: str
    as_of_date: date
    tenants_synced: int
    feature_count: int
    spec_version: str
    spec_hash: str
    source_gold_version: int
    materialized_at: datetime
    duration_ms: int


class OnlineStoreStatus(BaseModel):
    """Freshness and lineage status of the online feature store."""

    initialized: bool
    sync_id: str | None = None
    as_of_date: date | None = None
    tenant_count: int = 0
    spec_version: str | None = None
    spec_hash: str | None = None
    spec_matches_registry: bool = False
    source_gold_version: int | None = None
    materialized_at: datetime | None = None


class FeatureMismatch(BaseModel):
    """One detected offline-vs-online value discrepancy."""

    tenant_id: str
    feature_name: str
    offline_value: FeatureValue | None
    online_value: FeatureValue | None
    abs_diff: float | None = None


class ParityReport(BaseModel):
    """Comprehensive audit comparing offline Gold Delta features vs. online SQLite store."""

    checked_at: datetime
    as_of_date: date
    tolerance: float
    tenants_checked: int
    features_per_tenant: int
    total_comparisons: int
    spec_hash_match: bool
    missing_online_tenants: list[str] = Field(default_factory=list)
    extra_online_tenants: list[str] = Field(default_factory=list)
    mismatch_count: int = 0
    max_abs_diff: float = 0.0
    sample_mismatches: list[FeatureMismatch] = Field(default_factory=list)
    lookup_p50_ms: float = 0.0
    lookup_p95_ms: float = 0.0

    @property
    def passed(self) -> bool:
        return (
            self.spec_hash_match
            and not self.missing_online_tenants
            and not self.extra_online_tenants
            and self.mismatch_count == 0
        )


class OnlineFeatureStore:
    """Low-latency SQLite WAL online store for single-tenant & batch feature retrieval."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=30.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=NORMAL")
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS tenant_features (
                    tenant_id TEXT PRIMARY KEY,
                    as_of_date TEXT NOT NULL,
                    as_of_ts TEXT NOT NULL,
                    spec_version TEXT NOT NULL,
                    spec_hash TEXT NOT NULL,
                    source_gold_version INTEGER NOT NULL,
                    materialized_at TEXT NOT NULL,
                    features_json TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS materialization_metadata (
                    sync_id TEXT PRIMARY KEY,
                    as_of_date TEXT NOT NULL,
                    tenant_count INTEGER NOT NULL,
                    spec_version TEXT NOT NULL,
                    spec_hash TEXT NOT NULL,
                    source_gold_version INTEGER NOT NULL,
                    materialized_at TEXT NOT NULL,
                    duration_ms INTEGER NOT NULL
                )
                """
            )

    def materialize_from_gold(
        self,
        settings: LakehouseSettings,
        *,
        as_of_date: date | None = None,
    ) -> MaterializationReport:
        """Atomically sync one Gold snapshot date into the online serving store."""
        t0 = time.perf_counter()
        gold_path = settings.gold_dir / "tenant_feature_snapshots"
        gold_ver = table_version(gold_path)
        gold_df = read_delta(gold_path, version=gold_ver)

        if gold_df.height == 0:
            msg = "gold/tenant_feature_snapshots is empty; run `lakehouse features build` first."
            raise ValueError(msg)

        if as_of_date is None:
            max_date = gold_df["as_of_date"].max()
            if not isinstance(max_date, date):
                msg = "Unable to resolve latest as_of_date from Gold feature snapshots."
                raise ValueError(msg)
            target_date = max_date
        else:
            target_date = as_of_date

        slice_df = gold_df.filter(pl.col("as_of_date") == target_date).sort("tenant_id")
        if slice_df.height == 0:
            msg = f"No Gold feature snapshots found for as_of_date={target_date.isoformat()}."
            raise ValueError(msg)

        feat_cols = feature_columns()
        spec_hash = feature_spec_hash()
        sync_id = f"sync_{datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')}_{uuid4().hex[:6]}"
        materialized_at = datetime.now(UTC)
        materialized_iso = materialized_at.isoformat()

        records_to_insert: list[tuple[str, str, str, str, str, int, str, str]] = []
        for row in slice_df.iter_rows(named=True):
            features_payload: dict[str, FeatureValue] = {col: row[col] for col in feat_cols}
            row_ts = row["as_of_ts"]
            row_ts_iso = row_ts.isoformat() if isinstance(row_ts, datetime) else str(row_ts)
            records_to_insert.append(
                (
                    str(row["tenant_id"]),
                    target_date.isoformat(),
                    row_ts_iso,
                    FEATURE_SPEC_VERSION,
                    spec_hash,
                    gold_ver,
                    materialized_iso,
                    json.dumps(features_payload, sort_keys=True),
                )
            )

        # Atomic replacement inside one SQLite transaction: readers never observe partial state,
        # and newly churned tenants absent from the latest active Gold slice are evicted cleanly.
        with self._connect() as conn:
            conn.execute("DELETE FROM tenant_features")
            conn.executemany(
                """
                INSERT INTO tenant_features (
                    tenant_id,
                    as_of_date,
                    as_of_ts,
                    spec_version,
                    spec_hash,
                    source_gold_version,
                    materialized_at,
                    features_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                records_to_insert,
            )
            elapsed_ms = int((time.perf_counter() - t0) * 1000)
            conn.execute(
                """
                INSERT INTO materialization_metadata (
                    sync_id,
                    as_of_date,
                    tenant_count,
                    spec_version,
                    spec_hash,
                    source_gold_version,
                    materialized_at,
                    duration_ms
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    sync_id,
                    target_date.isoformat(),
                    len(records_to_insert),
                    FEATURE_SPEC_VERSION,
                    spec_hash,
                    gold_ver,
                    materialized_iso,
                    elapsed_ms,
                ),
            )

        return MaterializationReport(
            sync_id=sync_id,
            as_of_date=target_date,
            tenants_synced=len(records_to_insert),
            feature_count=len(feat_cols),
            spec_version=FEATURE_SPEC_VERSION,
            spec_hash=spec_hash,
            source_gold_version=gold_ver,
            materialized_at=materialized_at,
            duration_ms=elapsed_ms,
        )

    def get_features(self, tenant_id: str) -> OnlineFeatureRecord | None:
        """Retrieve a single tenant's online feature vector with measured latency."""
        t0 = time.perf_counter()
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT
                    tenant_id,
                    as_of_date,
                    as_of_ts,
                    spec_version,
                    spec_hash,
                    source_gold_version,
                    materialized_at,
                    features_json
                FROM tenant_features
                WHERE tenant_id = ?
                """,
                (tenant_id,),
            ).fetchone()
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 4)
        if row is None:
            return None
        return OnlineFeatureRecord(
            tenant_id=str(row["tenant_id"]),
            as_of_date=date.fromisoformat(str(row["as_of_date"])),
            as_of_ts=datetime.fromisoformat(str(row["as_of_ts"])),
            spec_version=str(row["spec_version"]),
            spec_hash=str(row["spec_hash"]),
            source_gold_version=int(row["source_gold_version"]),
            materialized_at=datetime.fromisoformat(str(row["materialized_at"])),
            features=json.loads(str(row["features_json"])),
            lookup_latency_ms=latency_ms,
        )

    def get_features_batch(self, tenant_ids: list[str]) -> dict[str, OnlineFeatureRecord]:
        """Retrieve online feature vectors for multiple tenants in one query."""
        if not tenant_ids:
            return {}
        t0 = time.perf_counter()
        placeholders = ", ".join("?" for _ in tenant_ids)
        with self._connect() as conn:
            rows = conn.execute(
                f"""
                SELECT
                    tenant_id,
                    as_of_date,
                    as_of_ts,
                    spec_version,
                    spec_hash,
                    source_gold_version,
                    materialized_at,
                    features_json
                FROM tenant_features
                WHERE tenant_id IN ({placeholders})
                """,
                tenant_ids,
            ).fetchall()
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 4)
        return {
            str(r["tenant_id"]): OnlineFeatureRecord(
                tenant_id=str(r["tenant_id"]),
                as_of_date=date.fromisoformat(str(r["as_of_date"])),
                as_of_ts=datetime.fromisoformat(str(r["as_of_ts"])),
                spec_version=str(r["spec_version"]),
                spec_hash=str(r["spec_hash"]),
                source_gold_version=int(r["source_gold_version"]),
                materialized_at=datetime.fromisoformat(str(r["materialized_at"])),
                features=json.loads(str(r["features_json"])),
                lookup_latency_ms=latency_ms,
            )
            for r in rows
        }

    def list_tenant_ids(self) -> list[str]:
        """Return sorted list of all tenant IDs currently materialized online."""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT tenant_id FROM tenant_features ORDER BY tenant_id"
            ).fetchall()
        return [str(r["tenant_id"]) for r in rows]

    def status(self) -> OnlineStoreStatus:
        """Return latest materialization metadata and spec_hash compatibility status."""
        with self._connect() as conn:
            meta = conn.execute(
                """
                SELECT
                    sync_id,
                    as_of_date,
                    tenant_count,
                    spec_version,
                    spec_hash,
                    source_gold_version,
                    materialized_at
                FROM materialization_metadata
                ORDER BY materialized_at DESC
                LIMIT 1
                """
            ).fetchone()
            cnt_row = conn.execute("SELECT COUNT(*) AS cnt FROM tenant_features").fetchone()

        if meta is None:
            return OnlineStoreStatus(initialized=False)

        live_count = int(cnt_row["cnt"]) if cnt_row is not None else 0
        stored_hash = str(meta["spec_hash"])
        return OnlineStoreStatus(
            initialized=True,
            sync_id=str(meta["sync_id"]),
            as_of_date=date.fromisoformat(str(meta["as_of_date"])),
            tenant_count=live_count,
            spec_version=str(meta["spec_version"]),
            spec_hash=stored_hash,
            spec_matches_registry=(stored_hash == feature_spec_hash()),
            source_gold_version=int(meta["source_gold_version"]),
            materialized_at=datetime.fromisoformat(str(meta["materialized_at"])),
        )


def verify_offline_online_parity(
    settings: LakehouseSettings,
    *,
    tolerance: float = 1e-9,
    as_of_date: date | None = None,
    max_sample_mismatches: int = 20,
    log_to_delta: bool = True,
) -> ParityReport:
    """Audit offline Gold Delta features vs. online SQLite store across all tenants & features.

    Checks spec-hash agreement, tenant set parity (missing or stale churned tenants),
    exact categorical/integer equality, and float absolute difference ``<= tolerance``.
    """
    store = OnlineFeatureStore(settings.online_db_path)
    st = store.status()
    if not st.initialized or st.as_of_date is None:
        msg = "Online feature store is empty. Run `lakehouse online sync` first."
        raise ValueError(msg)

    target_date = as_of_date or st.as_of_date
    checked_at = datetime.now(UTC)

    gold_df = read_delta(settings.gold_dir / "tenant_feature_snapshots").filter(
        pl.col("as_of_date") == target_date
    )
    offline_by_tenant: dict[str, dict[str, FeatureValue]] = {}
    feat_cols = feature_columns()
    for row in gold_df.iter_rows(named=True):
        offline_by_tenant[str(row["tenant_id"])] = {col: row[col] for col in feat_cols}

    online_ids = set(store.list_tenant_ids())
    offline_ids = set(offline_by_tenant.keys())

    missing_online = sorted(offline_ids - online_ids)
    extra_online = sorted(online_ids - offline_ids)
    common_ids = sorted(offline_ids & online_ids)

    dtype_by_col = {f.name: f.dtype for f in FEATURE_DEFINITIONS}
    mismatches: list[FeatureMismatch] = []
    mismatch_count = 0
    max_abs_diff = 0.0
    latencies_ms: list[float] = []
    expected_spec_hash = feature_spec_hash()
    spec_hash_match = st.spec_hash == expected_spec_hash

    for tid in common_ids:
        rec = store.get_features(tid)
        if rec is None:  # pragma: no cover - guarded by common_ids intersection
            continue
        latencies_ms.append(rec.lookup_latency_ms)
        if rec.spec_hash != expected_spec_hash:
            spec_hash_match = False

        offline_feats = offline_by_tenant[tid]
        online_feats = rec.features

        for col in feat_cols:
            off_val = offline_feats.get(col)
            on_val = online_feats.get(col)
            dtype = dtype_by_col[col]

            if dtype == "float64":
                if off_val is None or on_val is None:
                    is_match = off_val == on_val
                    diff_val: float | None = None
                else:
                    diff_val = abs(float(off_val) - float(on_val))
                    max_abs_diff = max(max_abs_diff, diff_val)
                    is_match = diff_val <= tolerance
                if not is_match:
                    mismatch_count += 1
                    if len(mismatches) < max_sample_mismatches:
                        mismatches.append(
                            FeatureMismatch(
                                tenant_id=tid,
                                feature_name=col,
                                offline_value=off_val,
                                online_value=on_val,
                                abs_diff=diff_val,
                            )
                        )
            else:
                if off_val != on_val:
                    mismatch_count += 1
                    if len(mismatches) < max_sample_mismatches:
                        mismatches.append(
                            FeatureMismatch(
                                tenant_id=tid,
                                feature_name=col,
                                offline_value=off_val,
                                online_value=on_val,
                                abs_diff=None,
                            )
                        )

    p50_ms = round(float(np.percentile(latencies_ms, 50)), 4) if latencies_ms else 0.0
    p95_ms = round(float(np.percentile(latencies_ms, 95)), 4) if latencies_ms else 0.0

    report = ParityReport(
        checked_at=checked_at,
        as_of_date=target_date,
        tolerance=tolerance,
        tenants_checked=len(common_ids),
        features_per_tenant=len(feat_cols),
        total_comparisons=len(common_ids) * len(feat_cols),
        spec_hash_match=spec_hash_match,
        missing_online_tenants=missing_online,
        extra_online_tenants=extra_online,
        mismatch_count=mismatch_count,
        max_abs_diff=max_abs_diff,
        sample_mismatches=mismatches,
        lookup_p50_ms=p50_ms,
        lookup_p95_ms=p95_ms,
    )

    if log_to_delta:
        audit_schema: dict[str, pl.DataType] = {
            "checked_at": pl.Datetime("us", "UTC"),
            "as_of_date": pl.Date(),
            "passed": pl.Boolean(),
            "spec_hash_match": pl.Boolean(),
            "tenants_checked": pl.Int64(),
            "total_comparisons": pl.Int64(),
            "missing_online_tenants": pl.Int64(),
            "extra_online_tenants": pl.Int64(),
            "mismatch_count": pl.Int64(),
            "max_abs_diff": pl.Float64(),
            "lookup_p50_ms": pl.Float64(),
            "lookup_p95_ms": pl.Float64(),
        }
        audit_row = pl.DataFrame(
            [
                {
                    "checked_at": checked_at,
                    "as_of_date": target_date,
                    "passed": report.passed,
                    "spec_hash_match": spec_hash_match,
                    "tenants_checked": report.tenants_checked,
                    "total_comparisons": report.total_comparisons,
                    "missing_online_tenants": len(missing_online),
                    "extra_online_tenants": len(extra_online),
                    "mismatch_count": mismatch_count,
                    "max_abs_diff": max_abs_diff,
                    "lookup_p50_ms": p50_ms,
                    "lookup_p95_ms": p95_ms,
                }
            ],
            schema=audit_schema,
        )
        write_delta(audit_row, settings.observability_dir / "parity_audit_log", mode="append")

    return report
