from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


def load_yaml(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle) or {}
    if not isinstance(data, dict):
        raise ValueError(f"Expected mapping in config file: {path}")
    return data


def merge_config(config_path: str | Path | None, overrides: dict[str, Any]) -> dict[str, Any]:
    config = load_yaml(config_path) if config_path else {}
    for key, value in overrides.items():
        if value is not None:
            config[key] = value
    return config

