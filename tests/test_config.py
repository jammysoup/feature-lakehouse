"""Tests for Pydantic Settings configuration."""

from __future__ import annotations

from pathlib import Path

import pytest

from feature_lakehouse.config import LakehouseSettings


def test_default_paths() -> None:
    settings = LakehouseSettings()
    assert settings.landing_dir == Path("data/landing")
    assert settings.bronze_dir == Path("data/bronze")
    assert settings.silver_dir == Path("data/silver")
    assert settings.gold_dir == Path("data/gold")
    assert settings.online_dir == Path("data/online")


def test_env_override_data_dir(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("LAKEHOUSE_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("LAKEHOUSE_DEFAULT_SEED", "999")
    settings = LakehouseSettings()
    assert settings.data_dir == tmp_path
    assert settings.default_seed == 999
    created = settings.ensure_landing_dir()
    assert created.exists()
    assert created == tmp_path / "landing"
