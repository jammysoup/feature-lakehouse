"""Thin typed wrapper over Rust-backed deltalake for Polars/Arrow interchange."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import polars as pl
from deltalake import DeltaTable, write_deltalake

WriteMode = Literal["error", "append", "overwrite", "ignore"]
SchemaMode = Literal["merge", "overwrite"]


def table_exists(path: Path) -> bool:
    """Return True if a valid Delta Lake transaction log exists at ``path``."""
    return (path / "_delta_log").is_dir()


def write_delta(
    df: pl.DataFrame,
    path: Path,
    *,
    mode: WriteMode = "append",
    schema_mode: SchemaMode | None = None,
    partition_by: list[str] | None = None,
) -> int:
    """Write a Polars DataFrame to a local Delta Lake table and return its new version."""
    path.mkdir(parents=True, exist_ok=True)
    arrow_table = df.to_arrow()
    write_deltalake(
        str(path),
        arrow_table,
        mode=mode,
        schema_mode=schema_mode,
        partition_by=partition_by,
    )
    return table_version(path)


def read_delta(path: Path, *, version: int | None = None) -> pl.DataFrame:
    """Read a Delta Lake table (optionally pinned to a historical version) into Polars."""
    dt = DeltaTable(str(path), version=version)
    arrow_tbl = dt.to_pyarrow_table(engine="datafusion")
    result = pl.from_arrow(arrow_tbl)
    if isinstance(result, pl.Series):  # pragma: no cover - Arrow Table always yields DataFrame
        return result.to_frame()
    return result


def table_version(path: Path) -> int:
    """Return the current commit version of a Delta Lake table."""
    return int(DeltaTable(str(path)).version())


def table_history(path: Path, limit: int | None = 20) -> list[dict[str, Any]]:
    """Return commit history entries for a Delta Lake table."""
    dt = DeltaTable(str(path))
    return list(dt.history(limit=limit))
