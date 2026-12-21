"""Command-line interface for feature-lakehouse."""

from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from feature_lakehouse import __version__
from feature_lakehouse.config import LakehouseSettings
from feature_lakehouse.inspector import inspect_telemetry_health, load_manifest
from feature_lakehouse.simulator.generator import TelemetrySimulator
from feature_lakehouse.simulator.profiles import PROFILES
from feature_lakehouse.simulator.schemas import SimulationConfig

app = typer.Typer(
    name="lakehouse",
    help="Local-first Medallion Lakehouse, Feature Store & Drift-Driven ML Platform.",
    no_args_is_help=True,
    rich_markup_mode="rich",
)
console = Console()


@app.command()
def info() -> None:
    """Display active lakehouse configuration, profiles, and milestone readiness."""
    settings = LakehouseSettings()
    console.print(
        Panel.fit(
            f"[bold cyan]feature-lakehouse[/bold cyan] [dim]v{__version__}[/dim]\n"
            "B2B Engineering SaaS Telemetry Lakehouse & Point-in-Time Feature Platform",
            border_style="cyan",
        )
    )

    paths_table = Table(title="Storage Layout", show_header=True, header_style="bold magenta")
    paths_table.add_column("Layer")
    paths_table.add_column("Path")
    paths_table.add_column("Status")

    layers = [
        ("Landing (Parquet)", settings.landing_dir),
        ("Bronze (Delta)", settings.bronze_dir),
        ("Silver (Delta + SCD2)", settings.silver_dir),
        ("Gold / Feature Store", settings.gold_dir),
        ("Online Store", settings.online_dir),
    ]
    for name, path in layers:
        status = "[green]ready[/green]" if path.exists() else "[dim]empty[/dim]"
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

    settings = LakehouseSettings()
    target_landing = (output_dir / "landing") if output_dir is not None else settings.landing_dir
    parsed_start = date.fromisoformat(start_date)

    sim_config = SimulationConfig(
        num_tenants=tenants,
        num_days=days,
        start_date=parsed_start,
        seed=seed,
        profile=profile,
        output_dir=target_landing,
        scale_events=scale_events,
    )

    with console.status(
        f"[bold cyan]Simulating {days}d x {tenants} tenants ({profile}, seed={seed})...[/bold cyan]"
    ):
        manifest = TelemetrySimulator(sim_config).run()

    console.print(
        f"[bold green]Simulation complete[/bold green] -> [cyan]{target_landing}[/cyan] "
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
    settings = LakehouseSettings()
    landing_dir = (data_dir / "landing") if data_dir is not None else settings.landing_dir

    try:
        manifest = load_manifest(landing_dir)
    except FileNotFoundError as exc:
        console.print(f"[bold red]{exc}[/bold red]")
        raise typer.Exit(code=1) from exc

    health = inspect_telemetry_health(landing_dir)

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


if __name__ == "__main__":
    app()
