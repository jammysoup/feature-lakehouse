"""Application configuration powered by Pydantic Settings."""

from __future__ import annotations

from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class LakehouseSettings(BaseSettings):
    """Centralized path and runtime settings for feature-lakehouse.

    Every value can be overridden via environment variables prefixed with
    ``LAKEHOUSE_`` (e.g., ``LAKEHOUSE_DATA_DIR=/tmp/lh``).
    """

    model_config = SettingsConfigDict(
        env_prefix="LAKEHOUSE_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    data_dir: Path = Field(
        default=Path("data"),
        description="Root directory for lakehouse layers, observability, and online stores.",
    )
    sql_views_dir: Path = Field(
        default=Path("sql_views"),
        description="Directory containing Git-versioned serving SQL view definitions.",
    )
    default_seed: int = Field(default=42, ge=0, description="Default RNG seed for determinism.")
    default_days: int = Field(default=60, ge=7, le=730, description="Default simulated days.")
    default_tenants: int = Field(default=150, ge=10, le=50_000, description="Default tenant count.")

    @property
    def landing_dir(self) -> Path:
        return self.data_dir / "landing"

    @property
    def bronze_dir(self) -> Path:
        return self.data_dir / "bronze"

    @property
    def silver_dir(self) -> Path:
        return self.data_dir / "silver"

    @property
    def gold_dir(self) -> Path:
        return self.data_dir / "gold"

    @property
    def observability_dir(self) -> Path:
        return self.data_dir / "observability"

    @property
    def online_dir(self) -> Path:
        return self.data_dir / "online"

    @property
    def online_db_path(self) -> Path:
        return self.online_dir / "features.sqlite"

    @property
    def models_dir(self) -> Path:
        return self.data_dir / "models"

    @property
    def catalog_db_path(self) -> Path:
        return self.data_dir / "catalog.duckdb"

    def ensure_landing_dir(self) -> Path:
        self.landing_dir.mkdir(parents=True, exist_ok=True)
        return self.landing_dir
