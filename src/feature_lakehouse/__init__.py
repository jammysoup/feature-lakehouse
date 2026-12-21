"""feature-lakehouse: Local-first Medallion Lakehouse, Feature Store & Drift-Driven ML Platform."""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("feature-lakehouse")
except PackageNotFoundError:  # pragma: no cover - editable fallback before install
    __version__ = "0.1.0"

__all__ = ["__version__"]
