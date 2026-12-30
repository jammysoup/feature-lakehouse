"""Tests for the Typer CLI."""

from __future__ import annotations

from pathlib import Path

from typer.testing import CliRunner

from feature_lakehouse.cli import app

runner = CliRunner()


def test_cli_info() -> None:
    result = runner.invoke(app, ["info"])
    assert result.exit_code == 0
    assert "feature-lakehouse" in result.stdout
    assert "baseline" in result.stdout
    assert "chaos" in result.stdout


def test_cli_simulate_and_inspect(tmp_path: Path) -> None:
    sim_res = runner.invoke(
        app,
        [
            "simulate",
            "--days",
            "10",
            "--tenants",
            "20",
            "--profile",
            "chaos",
            "--seed",
            "11",
            "--scale-events",
            "0.3",
            "--output-dir",
            str(tmp_path),
        ],
    )
    assert sim_res.exit_code == 0, sim_res.stdout
    assert "Simulation complete" in sim_res.stdout
    assert (tmp_path / "landing" / "manifest.json").exists()

    insp_res = runner.invoke(app, ["inspect", "--data-dir", str(tmp_path)])
    assert insp_res.exit_code == 0, insp_res.stdout
    assert "DuckDB Telemetry Health Scan" in insp_res.stdout


def test_cli_simulate_invalid_profile(tmp_path: Path) -> None:
    res = runner.invoke(
        app,
        ["simulate", "--profile", "does_not_exist", "--output-dir", str(tmp_path)],
    )
    assert res.exit_code == 2
    assert "Invalid profile" in res.stdout


def test_cli_inspect_missing_manifest(tmp_path: Path) -> None:
    res = runner.invoke(app, ["inspect", "--data-dir", str(tmp_path)])
    assert res.exit_code == 1
    assert "manifest.json" in res.stdout


def test_cli_full_m2_pipeline_and_drift_gate(tmp_path: Path) -> None:
    repo_views = Path(__file__).resolve().parent.parent / "sql_views"

    sim = runner.invoke(
        app,
        [
            "simulate",
            "--days",
            "35",
            "--tenants",
            "60",
            "--profile",
            "chaos",
            "--seed",
            "9",
            "--scale-events",
            "0.25",
            "--output-dir",
            str(tmp_path),
        ],
    )
    assert sim.exit_code == 0, sim.stdout

    ing = runner.invoke(app, ["ingest", "--data-dir", str(tmp_path)])
    assert ing.exit_code == 0, ing.stdout
    assert "Bronze ingestion complete" in ing.stdout

    # Idempotent re-run
    ing2 = runner.invoke(app, ["ingest", "--data-dir", str(tmp_path)])
    assert ing2.exit_code == 0, ing2.stdout
    assert "idempotent skip" in ing2.stdout

    trn = runner.invoke(app, ["transform", "--data-dir", str(tmp_path)])
    assert trn.exit_code == 0, trn.stdout
    assert "Silver transformation complete" in trn.stdout

    # Before view deploy, --fail-on-drift must exit 4
    pre_audit = runner.invoke(
        app,
        [
            "views",
            "audit",
            "--fail-on-drift",
            "--data-dir",
            str(tmp_path),
            "--views-dir",
            str(repo_views),
        ],
    )
    assert pre_audit.exit_code == 4

    dep = runner.invoke(
        app,
        ["views", "deploy", "--data-dir", str(tmp_path), "--views-dir", str(repo_views)],
    )
    assert dep.exit_code == 0, dep.stdout
    assert "vw_tenant_health_overview" in dep.stdout

    post_audit = runner.invoke(
        app,
        [
            "views",
            "audit",
            "--fail-on-drift",
            "--data-dir",
            str(tmp_path),
            "--views-dir",
            str(repo_views),
        ],
    )
    assert post_audit.exit_code == 0, post_audit.stdout

    cat = runner.invoke(app, ["features", "catalog"])
    assert cat.exit_code == 0, cat.stdout
    assert "events_ratio_7d_vs_30d" in cat.stdout

    feat = runner.invoke(
        app,
        [
            "features",
            "build",
            "--warmup-days",
            "7",
            "--horizon-days",
            "7",
            "--data-dir",
            str(tmp_path),
        ],
    )
    assert feat.exit_code == 0, feat.stdout
    assert "Gold Feature Store build complete" in feat.stdout

    sync = runner.invoke(app, ["online", "sync", "--data-dir", str(tmp_path)])
    assert sync.exit_code == 0, sync.stdout
    assert "Online feature sync complete" in sync.stdout

    parity = runner.invoke(
        app,
        ["online", "verify-parity", "--fail-on-mismatch", "--data-dir", str(tmp_path)],
    )
    assert parity.exit_code == 0, parity.stdout
    assert "PASSED" in parity.stdout

    get_one = runner.invoke(app, ["online", "get", "ten_00001", "--data-dir", str(tmp_path)])
    assert get_one.exit_code == 0, get_one.stdout
    assert "Online Feature Vector" in get_one.stdout

    train = runner.invoke(app, ["ml", "train", "--data-dir", str(tmp_path)])
    assert train.exit_code == 0, train.stdout
    assert "CHAMPION" in train.stdout

    models = runner.invoke(app, ["ml", "models", "--data-dir", str(tmp_path)])
    assert models.exit_code == 0, models.stdout
    assert "Lakehouse Model Registry" in models.stdout

    score = runner.invoke(app, ["ml", "score", "ten_00001", "--data-dir", str(tmp_path)])
    assert score.exit_code == 0, score.stdout
    assert "Top Per-Tenant Risk Drivers" in score.stdout

    top_risk = runner.invoke(app, ["ml", "top-risk", "--limit", "5", "--data-dir", str(tmp_path)])
    assert top_risk.exit_code == 0, top_risk.stdout
    assert "Expected ARR at Risk" in top_risk.stdout


def test_cli_ingest_strict_blocks_schema_evolution(tmp_path: Path) -> None:
    sim = runner.invoke(
        app,
        [
            "simulate",
            "--days",
            "14",
            "--tenants",
            "20",
            "--profile",
            "schema_evolution",
            "--seed",
            "33",
            "--scale-events",
            "0.25",
            "--output-dir",
            str(tmp_path),
        ],
    )
    assert sim.exit_code == 0, sim.stdout

    blocked = runner.invoke(
        app,
        ["ingest", "--schema-policy", "strict", "--data-dir", str(tmp_path)],
    )
    assert blocked.exit_code == 3
    assert "Schema Drift Blocked" in blocked.stdout
