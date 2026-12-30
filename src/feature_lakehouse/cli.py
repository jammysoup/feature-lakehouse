"""Command-line interface for feature-lakehouse."""

from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Annotated, cast

import typer
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from feature_lakehouse import __version__
from feature_lakehouse.config import LakehouseSettings
from feature_lakehouse.drift.view_guard import ViewStatus, build_local_view_guard
from feature_lakehouse.features import (
    FEATURE_DEFINITIONS,
    FEATURE_SPEC_VERSION,
    FeatureStoreBuilder,
    OnlineFeatureStore,
    feature_spec_hash,
    gold_delta_versions,
    verify_offline_online_parity,
)
from feature_lakehouse.inspector import inspect_telemetry_health, load_manifest
from feature_lakehouse.ml import (
    ChurnScorer,
    ChurnTrainer,
    FeatureSpecMismatchError,
    ModelRegistry,
    ModelStatus,
    RiskTier,
)
from feature_lakehouse.simulator.generator import TelemetrySimulator
from feature_lakehouse.simulator.profiles import PROFILES
from feature_lakehouse.simulator.schemas import SimulationConfig
from feature_lakehouse.storage.contracts import DriftSeverity, SchemaDriftError, SchemaPolicy
from feature_lakehouse.storage.medallion import (
    BronzeIngestor,
    SilverTransformer,
    current_delta_versions,
)

app = typer.Typer(
    name="lakehouse",
    help="Local-first Medallion Lakehouse, Feature Store & Drift-Driven ML Platform.",
    no_args_is_help=True,
    rich_markup_mode="rich",
)
views_app = typer.Typer(
    name="views",
    help="Audit and deploy Git-versioned serving SQL views with AST-normalized drift detection.",
    no_args_is_help=True,
    rich_markup_mode="rich",
)
features_app = typer.Typer(
    name="features",
    help="Build leakage-free Point-in-Time Gold features and inspect the Feature Registry.",
    no_args_is_help=True,
    rich_markup_mode="rich",
)
online_app = typer.Typer(
    name="online",
    help="Materialize low-latency online features and verify offline/online parity.",
    no_args_is_help=True,
    rich_markup_mode="rich",
)
ml_app = typer.Typer(
    name="ml",
    help="Train embargoed temporal churn models, manage Champion/Challenger registry, and score.",
    no_args_is_help=True,
    rich_markup_mode="rich",
)
app.add_typer(views_app, name="views")
app.add_typer(features_app, name="features")
app.add_typer(online_app, name="online")
app.add_typer(ml_app, name="ml")
console = Console()


def _resolve_settings(
    data_dir: Path | None = None,
    views_dir: Path | None = None,
) -> LakehouseSettings:
    settings = LakehouseSettings()
    updates: dict[str, Path] = {}
    if data_dir is not None:
        updates["data_dir"] = data_dir
    if views_dir is not None:
        updates["sql_views_dir"] = views_dir
    if updates:
        return settings.model_copy(update=updates)
    return settings


@app.command()
def info(
    data_dir: Annotated[
        Path | None,
        typer.Option("--data-dir", help="Override root data directory."),
    ] = None,
) -> None:
    """Display active lakehouse configuration, Delta versions, and simulation profiles."""
    settings = _resolve_settings(data_dir=data_dir)
    console.print(
        Panel.fit(
            f"[bold cyan]feature-lakehouse[/bold cyan] [dim]v{__version__}[/dim]\n"
            "B2B Engineering SaaS Telemetry Lakehouse & Point-in-Time Feature Platform",
            border_style="cyan",
        )
    )

    versions = current_delta_versions(settings)
    gold_vers = gold_delta_versions(settings.gold_dir)
    paths_table = Table(title="Storage Layout", show_header=True, header_style="bold magenta")
    paths_table.add_column("Layer")
    paths_table.add_column("Path")
    paths_table.add_column("Status")

    layers: list[tuple[str, Path, dict[str, int] | None]] = [
        ("Landing (Parquet)", settings.landing_dir, None),
        ("Bronze (Delta)", settings.bronze_dir, versions["bronze"]),
        ("Silver (Delta + SCD2)", settings.silver_dir, versions["silver"]),
        ("Observability (Delta)", settings.observability_dir, versions["observability"]),
        ("Gold / Feature Store", settings.gold_dir, gold_vers),
        ("Online Store", settings.online_dir, None),
    ]
    for name, path, layer_tables in layers:
        if layer_tables:
            status = f"[green]{len(layer_tables)} Delta tables[/green]"
        elif path.exists():
            status = "[green]ready[/green]"
        else:
            status = "[dim]empty[/dim]"
        paths_table.add_row(name, str(path), status)
    console.print(paths_table)

    prof_table = Table(title="Simulation Profiles", show_header=True, header_style="bold cyan")
    prof_table.add_column("Profile", style="bold")
    prof_table.add_column("Description")
    for p in PROFILES.values():
        prof_table.add_row(p.name, p.description)
    console.print(prof_table)


@app.command()
def simulate(
    days: Annotated[
        int, typer.Option("--days", "-d", min=7, max=730, help="Days to simulate.")
    ] = 60,
    tenants: Annotated[
        int, typer.Option("--tenants", "-t", min=10, max=50_000, help="Number of B2B tenants.")
    ] = 150,
    profile: Annotated[
        str,
        typer.Option(
            "--profile",
            "-p",
            help="Simulation regime: baseline | chaos | drift | schema_evolution.",
        ),
    ] = "baseline",
    seed: Annotated[int, typer.Option("--seed", "-s", min=0, help="Deterministic RNG seed.")] = 42,
    start_date: Annotated[
        str, typer.Option("--start-date", help="Simulation start date (YYYY-MM-DD).")
    ] = "2026-01-01",
    scale_events: Annotated[
        float,
        typer.Option("--scale-events", min=0.1, max=10.0, help="Telemetry volume multiplier."),
    ] = 1.0,
    output_dir: Annotated[
        Path | None,
        typer.Option(
            "--output-dir", "-o", help="Override root data directory (writes to <dir>/landing)."
        ),
    ] = None,
) -> None:
    """Generate deterministic, partitioned B2B SaaS telemetry landing feeds."""
    if profile not in PROFILES:
        valid = ", ".join(PROFILES.keys())
        console.print(f"[bold red]Invalid profile '{profile}'.[/bold red] Choose from: {valid}")
        raise typer.Exit(code=2)

    settings = _resolve_settings(data_dir=output_dir)
    parsed_start = date.fromisoformat(start_date)

    sim_config = SimulationConfig(
        num_tenants=tenants,
        num_days=days,
        start_date=parsed_start,
        seed=seed,
        profile=profile,
        output_dir=settings.landing_dir,
        scale_events=scale_events,
    )

    with console.status(
        f"[bold cyan]Simulating {days}d x {tenants} tenants ({profile}, seed={seed})...[/bold cyan]"
    ):
        manifest = TelemetrySimulator(sim_config).run()

    console.print(
        f"[bold green]Simulation complete[/bold green] -> [cyan]{settings.landing_dir}[/cyan] "
        f"({manifest.start_date} to {manifest.end_date}, "
        f"churn={manifest.churned_tenants}/{manifest.num_tenants} [{manifest.churn_rate:.1%}])"
    )

    feed_table = Table(title="Generated Landing Feeds", show_header=True, header_style="bold cyan")
    feed_table.add_column("Feed", style="bold")
    feed_table.add_column("Rows", justify="right")
    feed_table.add_column("Partitions", justify="right")
    feed_table.add_column("Columns", justify="right")
    for feed_name, summary in manifest.feeds.items():
        feed_table.add_row(
            feed_name,
            f"{summary.rows:,}",
            str(summary.partitions),
            str(len(summary.columns)),
        )
    console.print(feed_table)

    faults = manifest.injected_faults
    fault_table = Table(title="Injected Fault Ledger (Ground Truth)", header_style="bold yellow")
    fault_table.add_column("Fault Category")
    fault_table.add_column("Count", justify="right")
    fault_table.add_row("Duplicate telemetry events", f"{faults.duplicate_telemetry_events:,}")
    fault_table.add_row("Null tenant_ids", f"{faults.null_tenant_ids:,}")
    fault_table.add_row("Negative durations", f"{faults.negative_durations:,}")
    fault_table.add_row("Orphan tenant_ids", f"{faults.orphan_tenant_ids:,}")
    fault_table.add_row("Late-arriving events (3-7d)", f"{faults.late_arriving_events:,}")
    fault_table.add_row("[bold]Total[/bold]", f"[bold]{faults.total_faults:,}[/bold]")
    console.print(fault_table)


@app.command()
def inspect(
    data_dir: Annotated[
        Path | None,
        typer.Option("--data-dir", help="Root data directory containing landing/."),
    ] = None,
) -> None:
    """Query landed Parquet partitions with DuckDB and report data quality health."""
    settings = _resolve_settings(data_dir=data_dir)

    try:
        manifest = load_manifest(settings.landing_dir)
    except FileNotFoundError as exc:
        console.print(f"[bold red]{exc}[/bold red]")
        raise typer.Exit(code=1) from exc

    health = inspect_telemetry_health(settings.landing_dir)

    console.print(
        Panel.fit(
            f"[bold cyan]Landing Zone Audit[/bold cyan]  |  "
            f"profile=[bold]{manifest.profile}[/bold]  |  "
            f"seed=[bold]{manifest.seed}[/bold]  |  "
            f"window={manifest.start_date}..{manifest.end_date}",
            border_style="cyan",
        )
    )

    audit = Table(title="DuckDB Telemetry Health Scan", header_style="bold green")
    audit.add_column("Metric")
    audit.add_column("Observed (SQL)", justify="right")
    audit.add_row("Total telemetry rows", f"{health.total_rows:,}")
    audit.add_row("Distinct event_ids", f"{health.distinct_events:,}")
    audit.add_row("Duplicate rows", f"{health.duplicate_rows:,}")
    audit.add_row("Null tenant_id rows", f"{health.null_tenant_rows:,}")
    audit.add_row("Negative duration_ms rows", f"{health.negative_duration_rows:,}")
    audit.add_row("Orphan tenant_id rows", f"{health.orphan_tenant_rows:,}")
    audit.add_row("Late-arriving rows (event_ts < dt)", f"{health.late_arriving_rows:,}")
    audit.add_row(
        "Latency p50 / p95 (valid rows)",
        f"{health.p50_duration_ms:.1f} ms / {health.p95_duration_ms:.1f} ms",
    )
    audit.add_row("HTTP 4xx/5xx error rate", f"{health.error_rate_pct:.2f}%")
    console.print(audit)


@app.command()
def ingest(
    schema_policy: Annotated[
        str,
        typer.Option(
            "--schema-policy",
            help="Schema drift enforcement policy: allow_additive | strict.",
        ),
    ] = "allow_additive",
    force: Annotated[
        bool,
        typer.Option("--force", help="Ingest even if this landing batch fingerprint was seen."),
    ] = False,
    data_dir: Annotated[
        Path | None,
        typer.Option("--data-dir", help="Root data directory containing landing/."),
    ] = None,
) -> None:
    """Ingest landed Parquet feeds into append-only Bronze Delta tables with drift checks."""
    if schema_policy not in ("allow_additive", "strict"):
        console.print(
            f"[bold red]Invalid schema policy '{schema_policy}'.[/bold red] "
            "Choose from: allow_additive, strict"
        )
        raise typer.Exit(code=2)

    settings = _resolve_settings(data_dir=data_dir)
    policy = cast(SchemaPolicy, schema_policy)

    try:
        report = BronzeIngestor(settings).run(schema_policy=policy, force=force)
    except FileNotFoundError as exc:
        console.print(f"[bold red]{exc}[/bold red]")
        raise typer.Exit(code=1) from exc
    except SchemaDriftError as exc:
        console.print(Panel.fit(f"[bold red]{exc}[/bold red]", title="Schema Drift Blocked"))
        raise typer.Exit(code=3) from exc

    if report.skipped:
        console.print(
            f"[yellow]Batch fingerprint {report.batch_fingerprint} already ingested "
            "(idempotent skip). Pass --force to re-ingest.[/yellow]"
        )
        return

    console.print(
        f"[bold green]Bronze ingestion complete[/bold green] "
        f"(batch={report.batch_id}, fingerprint={report.batch_fingerprint}, "
        f"{report.duration_ms} ms)"
    )

    tbl = Table(title="Bronze Delta Tables", header_style="bold cyan")
    tbl.add_column("Feed", style="bold")
    tbl.add_column("Rows", justify="right")
    tbl.add_column("Delta Version", justify="right")
    tbl.add_column("Schema Drift")
    for feed in report.feeds:
        if feed.drift_severity == DriftSeverity.NONE:
            drift_badge = "[green]none[/green]"
        else:
            cols = ", ".join(feed.added_columns)
            drift_badge = f"[yellow]additive (+{cols})[/yellow]"
        tbl.add_row(feed.feed, f"{feed.rows_ingested:,}", f"v{feed.delta_version}", drift_badge)
    console.print(tbl)


@app.command()
def transform(
    data_dir: Annotated[
        Path | None,
        typer.Option("--data-dir", help="Root data directory containing bronze/."),
    ] = None,
) -> None:
    """Build Silver Delta tables, lossless Quarantine table, and SCD Type 2 history."""
    settings = _resolve_settings(data_dir=data_dir)
    try:
        report = SilverTransformer(settings).run()
    except Exception as exc:
        console.print(f"[bold red]Silver transformation failed:[/bold red] {exc}")
        raise typer.Exit(code=1) from exc

    console.print(
        f"[bold green]Silver transformation complete[/bold green] "
        f"(run={report.run_id}, {report.duration_ms} ms)"
    )

    rec = Table(title="Lossless Telemetry Reconciliation", header_style="bold green")
    rec.add_column("Metric")
    rec.add_column("Count", justify="right")
    rec.add_row("Bronze telemetry input", f"{report.bronze_telemetry_rows:,}")
    rec.add_row("Silver clean valid rows", f"{report.silver_telemetry_rows:,}")
    rec.add_row("Quarantined rows (dead-letter)", f"{report.quarantined_rows:,}")
    rec.add_row(
        "Reconciliation check (valid + quarantine)",
        f"{report.silver_telemetry_rows + report.quarantined_rows:,}",
    )
    rec.add_row("Valid late arrivals preserved", f"{report.late_arrival_rows:,}")
    rec.add_row(
        "SCD Type 2 subscription rows (current)",
        f"{report.scd2_rows:,} ({report.scd2_current_rows:,} current)",
    )
    console.print(rec)

    q_tbl = Table(title="Quarantine Breakdown by Rule", header_style="bold yellow")
    q_tbl.add_column("Failure Rule")
    q_tbl.add_column("Rows Flagged", justify="right")
    for rule, count in report.quarantine_by_reason.items():
        q_tbl.add_row(rule, f"{count:,}")
    console.print(q_tbl)


@views_app.command("deploy")
def views_deploy(
    data_dir: Annotated[
        Path | None,
        typer.Option("--data-dir", help="Root data directory containing silver/."),
    ] = None,
    views_dir: Annotated[
        Path | None,
        typer.Option("--views-dir", help="Directory containing Git-versioned .sql view files."),
    ] = None,
) -> None:
    """Deploy Git-versioned SQL views in topological order into the local DuckDB catalog."""
    settings = _resolve_settings(data_dir=data_dir, views_dir=views_dir)
    try:
        adapter, guard = build_local_view_guard(settings)
        order = guard.deploy()
    except Exception as exc:
        console.print(f"[bold red]View deployment failed:[/bold red] {exc}")
        raise typer.Exit(code=1) from exc

    tbl = Table(title="Deployed Serving SQL Views (Topological Order)", header_style="bold cyan")
    tbl.add_column("#", justify="right")
    tbl.add_column("View", style="bold")
    tbl.add_column("Live Row Count", justify="right")
    for idx, view_name in enumerate(order, start=1):
        row_count = adapter.query_view_count(view_name)
        tbl.add_row(str(idx), f"serving.{view_name}", f"{row_count:,}")
    console.print(tbl)


@views_app.command("audit")
def views_audit(
    fail_on_drift: Annotated[
        bool,
        typer.Option("--fail-on-drift", help="Exit with code 4 if any SQL view drift is detected."),
    ] = False,
    data_dir: Annotated[
        Path | None,
        typer.Option("--data-dir", help="Root data directory containing catalog.duckdb."),
    ] = None,
    views_dir: Annotated[
        Path | None,
        typer.Option("--views-dir", help="Directory containing Git-versioned .sql view files."),
    ] = None,
) -> None:
    """Audit live SQL catalog views against Git using sqlglot AST normalization."""
    settings = _resolve_settings(data_dir=data_dir, views_dir=views_dir)
    try:
        _, guard = build_local_view_guard(settings)
        report = guard.audit()
    except Exception as exc:
        console.print(f"[bold red]View audit failed:[/bold red] {exc}")
        raise typer.Exit(code=1) from exc

    status_styles = {
        ViewStatus.IN_SYNC: "[green]in_sync[/green]",
        ViewStatus.MISSING: "[yellow]missing[/yellow]",
        ViewStatus.DRIFTED: "[bold red]drifted[/bold red]",
        ViewStatus.ORPHANED: "[magenta]orphaned[/magenta]",
    }

    tbl = Table(title="AST-Normalized SQL View Drift Audit", header_style="bold cyan")
    tbl.add_column("View", style="bold")
    tbl.add_column("Status")
    tbl.add_column("Git AST Hash")
    tbl.add_column("Live AST Hash")
    for entry in report.entries:
        tbl.add_row(
            entry.view_name,
            status_styles[entry.status],
            entry.git_hash or "-",
            entry.live_hash or "-",
        )
    console.print(tbl)

    for entry in report.entries:
        if entry.diff:
            console.print(
                Panel(entry.diff, title=f"AST Diff: {entry.view_name}", border_style="red")
            )

    if fail_on_drift and report.has_drift:
        console.print("[bold red]SQL view drift detected (--fail-on-drift enabled).[/bold red]")
        raise typer.Exit(code=4)


@features_app.command("catalog")
def features_catalog() -> None:
    """Display the declarative Feature Registry and canonical spec hash."""
    spec_hash = feature_spec_hash()
    console.print(
        Panel.fit(
            f"[bold cyan]Feature Registry[/bold cyan]  |  "
            f"version=[bold]{FEATURE_SPEC_VERSION}[/bold]  |  "
            f"spec_hash=[bold]{spec_hash}[/bold]  |  "
            f"features=[bold]{len(FEATURE_DEFINITIONS)}[/bold]",
            border_style="cyan",
        )
    )

    tbl = Table(title="Registered Point-in-Time Features", header_style="bold cyan")
    tbl.add_column("Feature", style="bold", no_wrap=True)
    tbl.add_column("Group")
    tbl.add_column("Window")
    tbl.add_column("Dtype")
    tbl.add_column("Description")
    for feat in FEATURE_DEFINITIONS:
        tbl.add_row(feat.name, feat.group.value, feat.window, feat.dtype, feat.description)
    console.print(tbl)


@features_app.command("build")
def features_build(
    warmup_days: Annotated[
        int,
        typer.Option("--warmup-days", min=1, max=60, help="Initial warm-up days before snapshots."),
    ] = 7,
    horizon_days: Annotated[
        int,
        typer.Option(
            "--horizon-days",
            min=3,
            max=90,
            help="Forward churn label horizon (right-censored cleanly at window edge).",
        ),
    ] = 14,
    data_dir: Annotated[
        Path | None,
        typer.Option("--data-dir", help="Root data directory containing silver/."),
    ] = None,
) -> None:
    """Build Gold daily KPIs, Point-in-Time feature snapshots, and right-censored training set."""
    settings = _resolve_settings(data_dir=data_dir)
    try:
        report = FeatureStoreBuilder(settings).build(
            warmup_days=warmup_days,
            horizon_days=horizon_days,
        )
    except Exception as exc:
        console.print(f"[bold red]Feature build failed:[/bold red] {exc}")
        raise typer.Exit(code=1) from exc

    console.print(
        f"[bold green]Gold Feature Store build complete[/bold green] "
        f"(snapshot={report.snapshot_id}, spec_hash={report.spec_hash}, {report.duration_ms} ms)"
    )

    tbl = Table(title="Point-in-Time Feature Store Summary", header_style="bold green")
    tbl.add_column("Metric")
    tbl.add_column("Value", justify="right")
    tbl.add_row("Snapshot dates", f"{report.snapshot_dates:,}")
    tbl.add_row("Gold daily KPI rows", f"{report.daily_kpi_rows:,}")
    tbl.add_row("Feature snapshot rows (all active)", f"{report.feature_snapshot_rows:,}")
    tbl.add_row(
        f"Training rows (horizon={report.horizon_days}d)",
        f"{report.training_rows:,}",
    )
    tbl.add_row(
        "Positive churn labels",
        f"{report.positive_labels:,} ({report.positive_rate:.2%})",
    )
    tbl.add_row("Right-censored rows excluded", f"{report.censored_rows_excluded:,}")
    console.print(tbl)

    pin_tbl = Table(title="Pinned Silver Delta Source Versions", header_style="bold cyan")
    pin_tbl.add_column("Silver Table", style="bold")
    pin_tbl.add_column("Pinned Commit", justify="right")
    for name, ver in sorted(report.silver_versions.items()):
        pin_tbl.add_row(name, f"v{ver}")
    console.print(pin_tbl)


@online_app.command("sync")
def online_sync(
    as_of_date: Annotated[
        str | None,
        typer.Option(
            "--as-of-date", help="Specific Gold snapshot date (YYYY-MM-DD); defaults to latest."
        ),
    ] = None,
    data_dir: Annotated[
        Path | None,
        typer.Option("--data-dir", help="Root data directory containing gold/."),
    ] = None,
) -> None:
    """Materialize the latest Gold Point-in-Time snapshot into SQLite WAL online storage."""
    settings = _resolve_settings(data_dir=data_dir)
    parsed_date = date.fromisoformat(as_of_date) if as_of_date is not None else None
    try:
        store = OnlineFeatureStore(settings.online_db_path)
        report = store.materialize_from_gold(settings, as_of_date=parsed_date)
    except Exception as exc:
        console.print(f"[bold red]Online sync failed:[/bold red] {exc}")
        raise typer.Exit(code=1) from exc

    console.print(
        f"[bold green]Online feature sync complete[/bold green] "
        f"(sync={report.sync_id}, {report.duration_ms} ms)"
    )

    tbl = Table(title="Online Feature Store Materialization", header_style="bold cyan")
    tbl.add_column("Metric")
    tbl.add_column("Value", justify="right")
    tbl.add_row("Target SQLite DB", str(settings.online_db_path))
    tbl.add_row("Materialized as_of_date", report.as_of_date.isoformat())
    tbl.add_row("Active tenants synced", f"{report.tenants_synced:,}")
    tbl.add_row("Features per tenant", str(report.feature_count))
    tbl.add_row("Source Gold Delta version", f"v{report.source_gold_version}")
    tbl.add_row("Feature spec hash", report.spec_hash)
    console.print(tbl)


@online_app.command("get")
def online_get(
    tenant_id: Annotated[str, typer.Argument(help="Tenant ID to fetch (e.g. ten_00001).")],
    data_dir: Annotated[
        Path | None,
        typer.Option("--data-dir", help="Root data directory containing online/."),
    ] = None,
) -> None:
    """Fetch a single tenant's materialized feature vector from the online store."""
    settings = _resolve_settings(data_dir=data_dir)
    if not settings.online_db_path.exists():
        console.print(
            "[bold red]Online store not initialized. Run `lakehouse online sync`.[/bold red]"
        )
        raise typer.Exit(code=1)

    record = OnlineFeatureStore(settings.online_db_path).get_features(tenant_id)
    if record is None:
        console.print(
            f"[bold red]Tenant '{tenant_id}' not found in online feature store.[/bold red]"
        )
        raise typer.Exit(code=1)

    console.print(
        Panel.fit(
            f"[bold cyan]{record.tenant_id}[/bold cyan]  |  "
            f"as_of=[bold]{record.as_of_date}[/bold]  |  "
            f"gold=v{record.source_gold_version}  |  "
            f"lookup=[bold green]{record.lookup_latency_ms:.3f} ms[/bold green]",
            border_style="cyan",
        )
    )

    tbl = Table(title="Online Feature Vector", header_style="bold green")
    tbl.add_column("Feature", style="bold", no_wrap=True)
    tbl.add_column("Value", justify="right")
    for name, val in record.features.items():
        tbl.add_row(name, str(val))
    console.print(tbl)


@online_app.command("verify-parity")
def online_verify_parity(
    tolerance: Annotated[
        float,
        typer.Option("--tolerance", min=0.0, help="Maximum allowed float absolute error."),
    ] = 1e-9,
    fail_on_mismatch: Annotated[
        bool,
        typer.Option("--fail-on-mismatch", help="Exit with code 5 if any parity skew is detected."),
    ] = False,
    data_dir: Annotated[
        Path | None,
        typer.Option("--data-dir", help="Root data directory containing gold/ and online/."),
    ] = None,
) -> None:
    """Verify zero training-serving skew between offline Gold Delta and online SQLite features."""
    settings = _resolve_settings(data_dir=data_dir)
    try:
        report = verify_offline_online_parity(settings, tolerance=tolerance)
    except Exception as exc:
        console.print(f"[bold red]Parity check failed:[/bold red] {exc}")
        raise typer.Exit(code=1) from exc

    badge = "[bold green]PASSED[/bold green]" if report.passed else "[bold red]FAILED[/bold red]"
    console.print(
        Panel.fit(
            f"Offline/Online Parity Gate: {badge}  |  "
            f"as_of=[bold]{report.as_of_date}[/bold]  |  "
            f"tolerance={report.tolerance:.1e}",
            border_style="green" if report.passed else "red",
        )
    )

    tbl = Table(title="Parity Verification Scorecard", header_style="bold cyan")
    tbl.add_column("Metric")
    tbl.add_column("Result", justify="right")
    tbl.add_row("Tenants checked", f"{report.tenants_checked:,}")
    tbl.add_row("Total feature comparisons", f"{report.total_comparisons:,}")
    tbl.add_row("Spec hash matches registry", "yes" if report.spec_hash_match else "NO")
    tbl.add_row("Missing online tenants", str(len(report.missing_online_tenants)))
    tbl.add_row("Stale/extra online tenants", str(len(report.extra_online_tenants)))
    tbl.add_row("Value mismatches", str(report.mismatch_count))
    tbl.add_row("Max float abs diff", f"{report.max_abs_diff:.3e}")
    tbl.add_row(
        "Online lookup latency (p50 / p95)",
        f"{report.lookup_p50_ms:.3f} ms / {report.lookup_p95_ms:.3f} ms",
    )
    console.print(tbl)

    if fail_on_mismatch and not report.passed:
        console.print(
            "[bold red]Offline/online feature skew detected (--fail-on-mismatch).[/bold red]"
        )
        raise typer.Exit(code=5)


@ml_app.command("train")
def ml_train(
    test_fraction: Annotated[
        float,
        typer.Option("--test-fraction", min=0.1, max=0.5, help="Chronological holdout share."),
    ] = 0.25,
    embargo_days: Annotated[
        int,
        typer.Option("--embargo-days", min=0, max=30, help="Embargo gap between train & test."),
    ] = 3,
    min_pr_auc_delta: Annotated[
        float,
        typer.Option("--min-pr-auc-delta", min=0.0, help="Min PR-AUC gain over champion."),
    ] = 0.0,
    force_promote: Annotated[
        bool,
        typer.Option("--force-promote", help="Promote trained model to champion unconditionally."),
    ] = False,
    seed: Annotated[int, typer.Option("--seed", "-s", min=0, help="Deterministic seed.")] = 42,
    data_dir: Annotated[
        Path | None,
        typer.Option("--data-dir", help="Root data directory containing gold/."),
    ] = None,
) -> None:
    """Train an embargoed temporal HistGradientBoosting churn model & evaluate promotion gate."""
    settings = _resolve_settings(data_dir=data_dir)
    try:
        card = ChurnTrainer(settings).train(
            test_fraction=test_fraction,
            embargo_days=embargo_days,
            seed=seed,
            min_pr_auc_delta=min_pr_auc_delta,
            force_promote=force_promote,
        )
    except Exception as exc:
        console.print(f"[bold red]Model training failed:[/bold red] {exc}")
        raise typer.Exit(code=1) from exc

    status_badge = (
        "[bold green]CHAMPION[/bold green]"
        if card.status == ModelStatus.CHAMPION
        else "[yellow]CHALLENGER[/yellow]"
    )
    console.print(
        Panel.fit(
            f"[bold cyan]{card.model_id}[/bold cyan]  |  status={status_badge}  |  "
            f"reason={card.promotion_reason}",
            border_style="green" if card.status == ModelStatus.CHAMPION else "yellow",
        )
    )

    m = card.metrics
    tbl = Table(title="Out-of-Time Holdout Evaluation", header_style="bold cyan")
    tbl.add_column("Metric")
    tbl.add_column("Value", justify="right")
    tbl.add_row(
        "Train window (rows / pos)",
        f"{card.train_start_date}..{card.train_end_date} "
        f"({card.train_rows:,} / {card.train_positives:,})",
    )
    tbl.add_row(
        "Test window (rows / pos)",
        f"{card.test_start_date}..{card.test_end_date} "
        f"({card.test_rows:,} / {card.test_positives:,})",
    )
    tbl.add_row("Applied embargo gap", f"{card.embargo_days} days")
    tbl.add_row("PR-AUC", f"{m.pr_auc:.4f}")
    tbl.add_row("ROC-AUC", f"{m.roc_auc:.4f}")
    tbl.add_row("Brier Score", f"{m.brier_score:.4f}")
    tbl.add_row("Precision @ Top 10%", f"{m.precision_at_10pct:.2%}")
    tbl.add_row("Recall @ Top 10%", f"{m.recall_at_10pct:.2%}")
    tbl.add_row(
        "ARR at Risk Captured @ Top 10%",
        f"${m.arr_at_risk_captured_top10pct_usd:,.0f} / ${m.arr_at_risk_total_usd:,.0f} "
        f"({m.arr_capture_rate_top10pct:.1%})",
    )
    tbl.add_row("Feature spec hash", card.spec_hash)
    console.print(tbl)

    if card.top_global_features:
        imp_tbl = Table(title="Top Global Churn Drivers", header_style="bold magenta")
        imp_tbl.add_column("Feature", style="bold")
        imp_tbl.add_column("Mean |Risk Delta|", justify="right")
        for feat_name, score in card.top_global_features[:7]:
            imp_tbl.add_row(feat_name, f"{score:.4f}")
        console.print(imp_tbl)


@ml_app.command("models")
def ml_models(
    data_dir: Annotated[
        Path | None,
        typer.Option("--data-dir", help="Root data directory containing observability/."),
    ] = None,
) -> None:
    """List registered models and Champion/Challenger lineage from Delta Lake."""
    settings = _resolve_settings(data_dir=data_dir)
    cards = ModelRegistry(settings).list_models()
    if not cards:
        console.print("[yellow]No models registered yet. Run `lakehouse ml train`.[/yellow]")
        return

    tbl = Table(title="Lakehouse Model Registry (Delta)", header_style="bold cyan")
    tbl.add_column("Model ID", style="bold", no_wrap=True)
    tbl.add_column("Status")
    tbl.add_column("PR-AUC", justify="right")
    tbl.add_column("ROC-AUC", justify="right")
    tbl.add_column("ARR Cap@10%", justify="right")
    tbl.add_column("Spec Hash")
    for c in cards:
        if c.status == ModelStatus.CHAMPION:
            st_str = "[bold green]champion[/bold green]"
        elif c.status == ModelStatus.CHALLENGER:
            st_str = "[yellow]challenger[/yellow]"
        else:
            st_str = "[dim]archived[/dim]"
        tbl.add_row(
            c.model_id,
            st_str,
            f"{c.metrics.pr_auc:.4f}",
            f"{c.metrics.roc_auc:.4f}",
            f"{c.metrics.arr_capture_rate_top10pct:.1%}",
            c.spec_hash,
        )
    console.print(tbl)


@ml_app.command("score")
def ml_score(
    tenant_id: Annotated[str, typer.Argument(help="Tenant ID to score from online store.")],
    data_dir: Annotated[
        Path | None,
        typer.Option("--data-dir", help="Root data directory containing online/ and models/."),
    ] = None,
) -> None:
    """Score one active tenant using the Champion model and display Top-5 risk drivers."""
    settings = _resolve_settings(data_dir=data_dir)
    try:
        pred = ChurnScorer(settings).score_tenant(tenant_id)
    except (FileNotFoundError, KeyError, FeatureSpecMismatchError) as exc:
        console.print(f"[bold red]Scoring failed:[/bold red] {exc}")
        raise typer.Exit(code=1) from exc

    tier_styles = {
        RiskTier.CRITICAL: "[bold red]CRITICAL[/bold red]",
        RiskTier.HIGH: "[red]HIGH[/red]",
        RiskTier.MEDIUM: "[yellow]MEDIUM[/yellow]",
        RiskTier.LOW: "[green]LOW[/green]",
    }
    console.print(
        Panel.fit(
            f"[bold cyan]{pred.tenant_id}[/bold cyan]  |  "
            f"Churn Prob=[bold]{pred.churn_probability:.2%}[/bold] "
            f"({tier_styles[pred.risk_tier]})  |  "
            f"Expected ARR at Risk=[bold]${pred.expected_arr_at_risk_usd:,.0f}[/bold]\n"
            f"model={pred.model_id}  |  lookup={pred.lookup_latency_ms:.3f} ms  |  "
            f"score={pred.scoring_latency_ms:.3f} ms",
            border_style="cyan",
        )
    )

    tbl = Table(
        title="Top Per-Tenant Risk Drivers (vs. Healthy Cohort)", header_style="bold yellow"
    )
    tbl.add_column("Feature", style="bold", no_wrap=True)
    tbl.add_column("Tenant Value", justify="right")
    tbl.add_column("Cohort Baseline", justify="right")
    tbl.add_column("Risk Delta", justify="right")
    for r in pred.top_reasons:
        delta_style = "red" if r.risk_delta > 0 else ("green" if r.risk_delta < 0 else "dim")
        tbl.add_row(
            r.feature,
            str(r.tenant_value),
            str(r.cohort_baseline),
            f"[{delta_style}]{r.risk_delta:+.4f}[/{delta_style}]",
        )
    console.print(tbl)


@ml_app.command("top-risk")
def ml_top_risk(
    limit: Annotated[int, typer.Option("--limit", "-n", min=1, max=100)] = 10,
    data_dir: Annotated[
        Path | None,
        typer.Option("--data-dir", help="Root data directory containing online/ and models/."),
    ] = None,
) -> None:
    """Rank active online tenants by expected ARR at risk using the Champion model."""
    settings = _resolve_settings(data_dir=data_dir)
    try:
        preds = ChurnScorer(settings).rank_at_risk_tenants(limit=limit)
    except Exception as exc:
        console.print(f"[bold red]Ranking failed:[/bold red] {exc}")
        raise typer.Exit(code=1) from exc

    tbl = Table(
        title=f"Top {len(preds)} Active Tenants by Expected ARR at Risk",
        header_style="bold red",
    )
    tbl.add_column("Tenant", style="bold")
    tbl.add_column("Risk Tier")
    tbl.add_column("Churn Prob", justify="right")
    tbl.add_column("MRR", justify="right")
    tbl.add_column("Exp. ARR at Risk", justify="right")
    tbl.add_column("Primary Driver")
    for p in preds:
        driver = p.top_reasons[0].feature if p.top_reasons else "-"
        tbl.add_row(
            p.tenant_id,
            p.risk_tier.value.upper(),
            f"{p.churn_probability:.1%}",
            f"${p.mrr_usd:,.0f}",
            f"${p.expected_arr_at_risk_usd:,.0f}",
            driver,
        )
    console.print(tbl)


if __name__ == "__main__":
    app()
