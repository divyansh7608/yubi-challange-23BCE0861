"""Tiny YAML loading helper shared by every config loader."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


def load_yaml(path: str | Path) -> dict[str, Any]:
    """Load a YAML file with ``safe_load`` and require a mapping at the top level.

    Raises TypeError if the document is empty or not a mapping.
    """
    with Path(path).open(encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    if not isinstance(data, dict):
        raise TypeError(f"{path}: expected a YAML mapping at the top level")
    return data
