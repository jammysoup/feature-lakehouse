"""Drift detection and governance engines (SQL view drift, schema drift, and telemetry)."""

from feature_lakehouse.drift.view_guard import (
    CyclicViewDependencyError,
    DuckDBViewAdapter,
    ViewAuditEntry,
    ViewCatalogAdapter,
    ViewDriftGuard,
    ViewDriftReport,
    ViewStatus,
    extract_view_dependencies,
    load_git_views,
    normalize_view_sql,
    resolve_deploy_order,
)

__all__ = [
    "CyclicViewDependencyError",
    "DuckDBViewAdapter",
    "ViewAuditEntry",
    "ViewCatalogAdapter",
    "ViewDriftGuard",
    "ViewDriftReport",
    "ViewStatus",
    "extract_view_dependencies",
    "load_git_views",
    "normalize_view_sql",
    "resolve_deploy_order",
]
