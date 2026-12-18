"""Load configs/config.yaml into a plain dict with paths resolved against the project root."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "config.yaml"


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    path = Path(path) if path else DEFAULT_CONFIG
    with open(path) as fh:
        cfg = yaml.safe_load(fh)
    return cfg


def resolve(path: str | Path) -> Path:
    """Relative paths in the config are relative to the project root, not the cwd."""
    p = Path(path)
    return p if p.is_absolute() else PROJECT_ROOT / p
