"""Load config.yaml and resolve paths relative to the project root."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    """Read the config; the ROSSMANN_CONFIG environment variable can point to another file."""
    path = Path(path or os.environ.get("ROSSMANN_CONFIG") or PROJECT_ROOT / "config.yaml")
    with open(path, encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def resolve(relative: str | Path) -> Path:
    """Turn a path from the config into an absolute path under the project root."""
    p = Path(relative)
    return p if p.is_absolute() else PROJECT_ROOT / p
