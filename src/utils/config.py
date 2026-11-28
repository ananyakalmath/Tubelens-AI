"""
Configuration loading utilities.

Every script and notebook in this project must read its paths and
hyperparameters through this module instead of hardcoding them. This keeps
`configs/config.yaml` as the single source of truth and makes experiments
reproducible and overridable from the command line.
"""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any, Optional

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "config.yaml"


class ConfigError(Exception):
    """Raised when a configuration file is missing or malformed."""


def load_config(config_path: Optional[str | Path] = None) -> dict[str, Any]:
    """Load the YAML configuration file into a plain dict.

    Parameters
    ----------
    config_path:
        Path to a YAML config file. Defaults to ``configs/config.yaml`` at
        the project root.

    Raises
    ------
    ConfigError
        If the file does not exist or cannot be parsed as YAML.
    """
    path = Path(config_path) if config_path is not None else DEFAULT_CONFIG_PATH
    if not path.is_file():
        raise ConfigError(
            f"Configuration file not found at '{path}'. "
            "Create it or pass an explicit --config path."
        )

    with open(path, "r") as f:
        try:
            cfg = yaml.safe_load(f)
        except yaml.YAMLError as exc:
            raise ConfigError(f"Failed to parse YAML config at '{path}': {exc}") from exc

    if not isinstance(cfg, dict):
        raise ConfigError(f"Config at '{path}' did not parse into a dictionary.")

    return cfg


def resolve_path(relative_path: str | Path) -> Path:
    """Resolve a path from the config relative to the project root.

    Does NOT check for existence — use `require_path_exists` for that. Many
    paths in the config (checkpoints, processed data) are legitimately
    expected to not exist yet at setup time.
    """
    p = Path(relative_path)
    return p if p.is_absolute() else (PROJECT_ROOT / p)


def require_path_exists(relative_path: str | Path, description: str = "") -> Path:
    """Resolve a path and raise a clear error if it does not exist.

    Use this before reading any dataset, annotation, or checkpoint file
    referenced in the config — never assume a path from `config.yaml`
    actually points at a real file until this has been called.
    """
    resolved = resolve_path(relative_path)
    if not resolved.exists():
        label = f" ({description})" if description else ""
        raise FileNotFoundError(
            f"Expected path does not exist{label}: '{resolved}'. "
            "Verify the dataset/checkpoint has been downloaded and the "
            "corresponding entry in configs/config.yaml is correct."
        )
    return resolved


def deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Recursively merge `override` into a copy of `base` and return it."""
    merged = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged
