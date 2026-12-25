"""AST-normalized SQL View Drift Guard and topological view deployer.

Solves a real enterprise lakehouse pain point (such as Microsoft Fabric Lakehouse
SQL Analytics Endpoint views): views live outside native Git sync and silently
drift across environments (sandbox -> dev -> test -> uat -> prod).

This module keeps versioned ``.sql`` files in Git, normalizes both Git and live
view definitions through ``sqlglot`` ASTs (ignoring comments, whitespace, and
keyword casing), detects ``MISSING``, ``DRIFTED``, and ``ORPHANED`` views, and
deploys views idempotently in topological dependency order through a minimal
``ViewCatalogAdapter`` protocol.
"""

from __future__ import annotations

import difflib
import hashlib
from collections import deque
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from typing import Protocol

import duckdb
import polars as pl
import sqlglot
from deltalake import DeltaTable
from pydantic import BaseModel, Field
from sqlglot import exp

from feature_lakehouse.config import LakehouseSettings
from feature_lakehouse.storage.delta import table_exists, write_delta

SILVER_BASE_TABLES: tuple[str, ...] = (
    "tenants",
    "telemetry_events",
    "quarantine_telemetry",
    "dim_subscriptions_scd2",
    "support_tickets",
    "invoices",
)


class ViewStatus(StrEnum):
    """Drift state of a single SQL view."""

    IN_SYNC = "in_sync"
    MISSING = "missing"
    DRIFTED = "drifted"
    ORPHANED = "orphaned"


class CyclicViewDependencyError(ValueError):
    """Raised when Git-managed views contain a cyclic dependency."""


class ViewAuditEntry(BaseModel):
    """Audit outcome for one SQL view."""

    view_name: str
    status: ViewStatus
    git_hash: str | None = None
    live_hash: str | None = None
    diff: str | None = None


class ViewDriftReport(BaseModel):
    """Aggregate audit report comparing Git-tracked views vs. a live SQL catalog."""

    dialect: str
    checked_at: datetime
    entries: list[ViewAuditEntry] = Field(default_factory=list)

    @property
    def has_drift(self) -> bool:
        return any(e.status != ViewStatus.IN_SYNC for e in self.entries)

    @property
    def counts_by_status(self) -> dict[str, int]:
        counts = {s.value: 0 for s in ViewStatus}
        for entry in self.entries:
            counts[entry.status.value] += 1
        return counts


class ViewCatalogAdapter(Protocol):
    """Minimal adapter protocol for auditing and deploying SQL views.

    Implement this 2-method interface to target any SQL engine—for example, a
    Microsoft Fabric Lakehouse SQL Analytics Endpoint via ``pyodbc`` + Entra ID
    token querying ``sys.views`` / ``sys.sql_modules`` and executing
    ``CREATE OR ALTER VIEW``.
    """

    dialect: str

    def list_live_views(self) -> dict[str, str]:
        """Return mapping of ``{view_name: sql_definition}`` currently in the catalog."""
        ...

    def apply_view(self, view_name: str, select_sql: str) -> None:
        """Create or replace ``view_name`` using the provided ``SELECT`` statement."""
        ...


def extract_select_ast(sql: str, *, dialect: str = "duckdb") -> exp.Expr:
    """Parse raw SQL (bare SELECT or CREATE VIEW ... AS SELECT) and return the SELECT AST."""
    parsed = sqlglot.parse_one(sql, read=dialect)
    if isinstance(parsed, exp.Create) and isinstance(parsed.expression, exp.Expr):
        return parsed.expression
    return parsed


def _unwrap_from_join_subqueries(select_node: exp.Select) -> None:
    """Flatten DuckDB-style ``FROM (a INNER JOIN b ON ...)`` nested join subqueries."""
    from_clause = select_node.args.get("from_")
    if not isinstance(from_clause, exp.From):
        return

    lifted_joins: list[exp.Join] = []
    current = from_clause.this
    while isinstance(current, exp.Subquery) and current.alias == "":
        outer_joins = current.args.get("joins") or []
        if outer_joins:
            lifted_joins = list(outer_joins) + lifted_joins
            current.set("joins", None)
        inner = current.this
        if isinstance(inner, exp.Table):
            inner_joins = inner.args.get("joins") or []
            if inner_joins:
                lifted_joins = list(inner_joins) + lifted_joins
                inner.set("joins", None)
            current = inner
            break
        if isinstance(inner, exp.Subquery):
            current = inner
            continue
        break

    if lifted_joins:
        from_clause.set("this", current)
        existing_joins = list(select_node.args.get("joins") or [])
        select_node.set("joins", lifted_joins + existing_joins)


def _canonicalize_ast(ast: exp.Expr, *, dialect: str) -> exp.Expr:
    """Normalize engine-serialized SQL quirks into a deterministic canonical AST.

    Handles dialect round-trip aliases (e.g. ``PERCENTILE_CONT`` vs ``QUANTILE_CONT``,
    DuckDB's ``COUNT_STAR()`` vs ``COUNT(*)``), redundant parentheses, and
    parenthesized ``FROM (a JOIN b)`` wrappers emitted by catalog serializers.
    """
    # One dialect round-trip unifies dialect-specific function aliases (e.g. PERCENTILE_CONT)
    roundtripped = sqlglot.parse_one(
        ast.sql(dialect=dialect, normalize=True, comments=False),
        read=dialect,
    )

    def _transform_node(node: exp.Expr) -> exp.Expr:
        if isinstance(node, exp.Anonymous) and node.name.lower() == "count_star":
            return exp.Count(this=exp.Star())
        if isinstance(node, exp.Paren):
            inner = node.this
            if isinstance(
                inner,
                (
                    exp.Paren,
                    exp.Column,
                    exp.Literal,
                    exp.Boolean,
                    exp.EQ,
                    exp.NEQ,
                    exp.GT,
                    exp.GTE,
                    exp.LT,
                    exp.LTE,
                    exp.In,
                    exp.Is,
                ),
            ):
                return inner
        if isinstance(node, exp.Select):
            _unwrap_from_join_subqueries(node)
        return node

    # Apply twice to flatten nested Paren / nested join Subqueries cleanly
    canonical = roundtripped.transform(_transform_node).transform(_transform_node)
    return canonical


def normalize_view_sql(sql: str, *, dialect: str = "duckdb") -> tuple[str, str]:
    """Return ``(canonical_sql, sha256_prefix)`` normalized via sqlglot AST.

    Formatting differences (indentation, comments, keyword casing, trailing
    semicolons, engine-added parentheses, or ``CREATE OR REPLACE VIEW`` wrappers)
    collapse to the exact same canonical SQL and hash.
    """
    ast = extract_select_ast(sql, dialect=dialect)
    canonical_ast = _canonicalize_ast(ast, dialect=dialect)
    canonical = canonical_ast.sql(dialect=dialect, normalize=True, comments=False, pretty=True)
    digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]
    return canonical, digest


def extract_view_dependencies(
    views: dict[str, str],
    *,
    dialect: str = "duckdb",
) -> dict[str, set[str]]:
    """Inspect each view's SQL AST to find references to other managed views."""
    managed = set(views.keys())
    deps: dict[str, set[str]] = {}
    for name, sql in views.items():
        ast = extract_select_ast(sql, dialect=dialect)
        referenced: set[str] = set()
        for tbl in ast.find_all(exp.Table):
            tbl_name = tbl.name
            if tbl_name in managed and tbl_name != name:
                referenced.add(tbl_name)
        deps[name] = referenced
    return deps


def resolve_deploy_order(
    views: dict[str, str],
    *,
    dialect: str = "duckdb",
) -> list[str]:
    """Topologically sort views so upstream dependencies deploy before dependents."""
    deps = extract_view_dependencies(views, dialect=dialect)
    in_degree: dict[str, int] = {name: len(reqs) for name, reqs in deps.items()}
    dependents: dict[str, list[str]] = {name: [] for name in views}
    for name, reqs in deps.items():
        for req in reqs:
            dependents[req].append(name)

    queue: deque[str] = deque(sorted(name for name, deg in in_degree.items() if deg == 0))
    ordered: list[str] = []

    while queue:
        current = queue.popleft()
        ordered.append(current)
        for child in sorted(dependents[current]):
            in_degree[child] -= 1
            if in_degree[child] == 0:
                queue.append(child)

    if len(ordered) != len(views):
        unresolved = sorted(set(views.keys()) - set(ordered))
        msg = f"Cyclic dependency detected among SQL views: {unresolved}"
        raise CyclicViewDependencyError(msg)

    return ordered


def load_git_views(views_dir: Path) -> dict[str, str]:
    """Load all ``*.sql`` files from ``views_dir`` keyed by filename stem."""
    if not views_dir.exists():
        msg = f"SQL views directory does not exist: {views_dir}"
        raise FileNotFoundError(msg)
    return {
        path.stem: path.read_text(encoding="utf-8").strip()
        for path in sorted(views_dir.glob("*.sql"))
    }


class DuckDBViewAdapter:
    """Local DuckDB catalog adapter mounted over Silver Delta Lake tables.

    Mounts each Silver Delta table's active Parquet files (resolved directly from
    ``_delta_log`` via ``deltalake.DeltaTable.file_uris()``) into the ``silver``
    schema, and manages Git-versioned serving views inside the ``serving`` schema.
    """

    dialect: str = "duckdb"

    def __init__(
        self,
        db_path: Path,
        silver_dir: Path,
        *,
        serving_schema: str = "serving",
    ) -> None:
        self.db_path = db_path
        self.silver_dir = silver_dir
        self.serving_schema = serving_schema
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._mount_silver_delta_tables()

    def _connect(self) -> duckdb.DuckDBPyConnection:
        return duckdb.connect(str(self.db_path))

    def _mount_silver_delta_tables(self) -> None:
        """Expose active Silver Delta table files in DuckDB's ``silver`` schema."""
        con = self._connect()
        try:
            con.execute("CREATE SCHEMA IF NOT EXISTS silver")
            con.execute(f"CREATE SCHEMA IF NOT EXISTS {self.serving_schema}")
            for table_name in SILVER_BASE_TABLES:
                delta_path = self.silver_dir / table_name
                if not table_exists(delta_path):
                    continue
                uris = DeltaTable(str(delta_path)).file_uris()
                if uris:
                    quoted = ", ".join(f"'{Path(u).as_posix()}'" for u in uris)
                    con.execute(
                        f"CREATE OR REPLACE VIEW silver.{table_name} AS "
                        f"SELECT * FROM read_parquet([{quoted}], union_by_name=true)"
                    )
        finally:
            con.close()

    def list_live_views(self) -> dict[str, str]:
        """Query DuckDB system metadata for all views in the managed serving schema."""
        con = self._connect()
        try:
            rows = con.execute(
                """
                SELECT view_name, sql
                FROM duckdb_views()
                WHERE schema_name = ? AND NOT internal
                ORDER BY view_name
                """,
                [self.serving_schema],
            ).fetchall()
            return {str(name): str(sql) for name, sql in rows}
        finally:
            con.close()

    def apply_view(self, view_name: str, select_sql: str) -> None:
        """Create or replace a view inside the managed serving schema."""
        ast = extract_select_ast(select_sql, dialect=self.dialect)
        clean_select = ast.sql(dialect=self.dialect)
        con = self._connect()
        try:
            con.execute(f"CREATE SCHEMA IF NOT EXISTS {self.serving_schema}")
            con.execute(
                f"CREATE OR REPLACE VIEW {self.serving_schema}.{view_name} AS {clean_select}"
            )
        finally:
            con.close()

    def execute_raw(self, sql: str) -> None:
        """Execute raw SQL against the catalog (useful for testing manual drift)."""
        con = self._connect()
        try:
            con.execute(sql)
        finally:
            con.close()

    def query_view_count(self, view_name: str) -> int:
        """Return row count of a deployed serving view to verify it is executable."""
        con = self._connect()
        try:
            row = con.execute(f"SELECT COUNT(*) FROM {self.serving_schema}.{view_name}").fetchone()
            assert row is not None
            return int(row[0])
        finally:
            con.close()


class ViewDriftGuard:
    """Audits and deploys Git-versioned SQL views via any ViewCatalogAdapter."""

    def __init__(
        self,
        adapter: ViewCatalogAdapter,
        views_dir: Path,
        *,
        observability_dir: Path | None = None,
    ) -> None:
        self.adapter = adapter
        self.views_dir = views_dir
        self.observability_dir = observability_dir

    def audit(self, *, log_to_delta: bool = True) -> ViewDriftReport:
        """Compare Git ``.sql`` view definitions against live catalog views."""
        git_views = load_git_views(self.views_dir)
        live_views = self.adapter.list_live_views()
        dialect = self.adapter.dialect
        checked_at = datetime.now(UTC)

        entries: list[ViewAuditEntry] = []
        all_names = sorted(set(git_views.keys()) | set(live_views.keys()))

        for name in all_names:
            in_git = name in git_views
            in_live = name in live_views

            if in_git and not in_live:
                _, git_hash = normalize_view_sql(git_views[name], dialect=dialect)
                entries.append(
                    ViewAuditEntry(view_name=name, status=ViewStatus.MISSING, git_hash=git_hash)
                )
            elif in_live and not in_git:
                _, live_hash = normalize_view_sql(live_views[name], dialect=dialect)
                entries.append(
                    ViewAuditEntry(view_name=name, status=ViewStatus.ORPHANED, live_hash=live_hash)
                )
            else:
                git_norm, git_hash = normalize_view_sql(git_views[name], dialect=dialect)
                live_norm, live_hash = normalize_view_sql(live_views[name], dialect=dialect)
                if git_hash == live_hash:
                    entries.append(
                        ViewAuditEntry(
                            view_name=name,
                            status=ViewStatus.IN_SYNC,
                            git_hash=git_hash,
                            live_hash=live_hash,
                        )
                    )
                else:
                    diff_text = "\n".join(
                        difflib.unified_diff(
                            git_norm.splitlines(),
                            live_norm.splitlines(),
                            fromfile=f"git/{name}.sql",
                            tofile=f"live/{name}",
                            lineterm="",
                        )
                    )
                    entries.append(
                        ViewAuditEntry(
                            view_name=name,
                            status=ViewStatus.DRIFTED,
                            git_hash=git_hash,
                            live_hash=live_hash,
                            diff=diff_text,
                        )
                    )

        report = ViewDriftReport(dialect=dialect, checked_at=checked_at, entries=entries)
        if log_to_delta and self.observability_dir is not None and entries:
            self._log_audit(report)
        return report

    def deploy(self) -> list[str]:
        """Deploy all Git-versioned SQL views in topological dependency order."""
        git_views = load_git_views(self.views_dir)
        order = resolve_deploy_order(git_views, dialect=self.adapter.dialect)
        for view_name in order:
            self.adapter.apply_view(view_name, git_views[view_name])
        return order

    def _log_audit(self, report: ViewDriftReport) -> None:
        assert self.observability_dir is not None
        rows = [
            {
                "checked_at": report.checked_at,
                "dialect": report.dialect,
                "view_name": e.view_name,
                "status": e.status.value,
                "git_hash": e.git_hash,
                "live_hash": e.live_hash,
            }
            for e in report.entries
        ]
        schema: dict[str, pl.DataType] = {
            "checked_at": pl.Datetime("us", "UTC"),
            "dialect": pl.String(),
            "view_name": pl.String(),
            "status": pl.String(),
            "git_hash": pl.String(),
            "live_hash": pl.String(),
        }
        write_delta(
            pl.DataFrame(rows, schema=schema),
            self.observability_dir / "view_drift_log",
            mode="append",
        )


def build_local_view_guard(settings: LakehouseSettings) -> tuple[DuckDBViewAdapter, ViewDriftGuard]:
    """Factory wiring DuckDBViewAdapter + ViewDriftGuard from LakehouseSettings."""
    adapter = DuckDBViewAdapter(
        db_path=settings.catalog_db_path,
        silver_dir=settings.silver_dir,
    )
    guard = ViewDriftGuard(
        adapter=adapter,
        views_dir=settings.sql_views_dir,
        observability_dir=settings.observability_dir,
    )
    return adapter, guard
