"""Layered configuration loading from YAML files."""

from __future__ import annotations

from typing import Any

import yaml


def _deep_merge(base: dict, override: dict) -> dict:
    """Recursively merge override into base."""
    result = base.copy()
    for key, value in override.items():
        if key in result and isinstance(result[key], dict) and isinstance(value, dict):
            result[key] = _deep_merge(result[key], value)
        else:
            result[key] = value
    return result


def load_config(*paths: str, overrides: dict[str, Any] | None = None) -> dict[str, Any]:
    """Load and merge multiple YAML config files with optional overrides.

    Files are merged left-to-right: later files override earlier ones.
    The ``overrides`` dict is applied last.
    """
    merged: dict[str, Any] = {}
    for path in paths:
        with open(path, "r") as f:
            data = yaml.safe_load(f) or {}
        merged = _deep_merge(merged, data)

    if overrides:
        merged = _deep_merge(merged, overrides)

    return merged
