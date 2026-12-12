"""Configuration loading utilities for EngineSense."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

DEFAULT_CONFIG_PATH = Path("config/pipeline_config.yaml")


def get_project_root(start_path: Path | None = None) -> Path:
    """Resolve the EngineSense repository root directory."""
    candidate = (start_path or Path.cwd()).resolve()
    if candidate.name == "notebooks":
        candidate = candidate.parent
    for parent in [candidate, *candidate.parents]:
        if (parent / "src").is_dir() and (parent / "config").is_dir():
            return parent
    return candidate


def load_config(config_path: str | Path | None = None) -> dict[str, Any]:
    """Load the YAML pipeline configuration from disk."""
    root = get_project_root()
    path = Path(config_path) if config_path is not None else root / DEFAULT_CONFIG_PATH
    if not path.is_absolute():
        path = root / path
    if not path.exists():
        raise FileNotFoundError(f"Configuration file not found: {path}")
    with path.open("r", encoding="utf-8") as fh:
        config = yaml.safe_load(fh)
    if not isinstance(config, dict):
        raise ValueError(f"Invalid configuration format in {path}; expected mapping.")
    return config
