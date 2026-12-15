"""src/cameragenie/config.py

Load a YAML experiment config into a plain dict, with optional overrides.
One YAML per experiment lives in configs/, so every results row can point
to the exact settings that produced it.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


def load_config(path: str | Path, overrides: dict[str, Any] | None = None) -> dict[str, Any]:
    with open(path) as f:
        cfg = yaml.safe_load(f) or {}
    if overrides:
        cfg.update(overrides)
    return cfg
