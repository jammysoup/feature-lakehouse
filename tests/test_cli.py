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
