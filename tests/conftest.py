"""Shared pytest fixtures."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import pytest

from feature_lakehouse.simulator.schemas import SimulationConfig


@pytest.fixture
def fast_sim_config(tmp_path: Path) -> SimulationConfig:
    """Small, fast deterministic simulation config for unit & integration tests."""
    return SimulationConfig(
        num_tenants=40,
        num_days=21,
        start_date=date(2026, 1, 1),
        seed=123,
        profile="baseline",
        output_dir=tmp_path / "landing",
        scale_events=0.35,
    )
