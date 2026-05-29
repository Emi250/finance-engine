"""Cached app version lookup from `pyproject.toml`.

Used by the decision snapshot to tag each row with the version of the engine
that produced it — so future audits know which build wrote any given row.

Falls back to None on any failure (missing file, malformed TOML, missing
key). The cache is process-local; in tests the LRU survives across cases,
which is fine because the version is fixed for a given import.
"""

from __future__ import annotations

import tomllib
from functools import lru_cache
from pathlib import Path

import structlog

logger = structlog.get_logger(__name__)

# `src/decisions/version.py` → repo root is two parents up.
_REPO_ROOT = Path(__file__).resolve().parents[2]


@lru_cache(maxsize=1)
def get_app_version() -> str | None:
    """Return the `[project].version` from pyproject.toml, or None on failure."""
    pyproject = _REPO_ROOT / "pyproject.toml"
    try:
        with pyproject.open("rb") as fh:
            data = tomllib.load(fh)
        version = data.get("project", {}).get("version")
        if isinstance(version, str) and version:
            return version
    except (OSError, tomllib.TOMLDecodeError) as exc:  # pragma: no cover - defensive
        logger.warning("app_version_lookup_failed", error=str(exc))
    return None


__all__ = ["get_app_version"]
