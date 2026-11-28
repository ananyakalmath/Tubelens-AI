"""Basic sanity tests for configuration loading utilities."""

from pathlib import Path

import pytest

from src.utils.config import ConfigError, load_config, resolve_path


def test_load_default_config():
    cfg = load_config()
    assert isinstance(cfg, dict)
    for section in ["project", "dataset", "preprocessing", "model", "training", "evaluation"]:
        assert section in cfg, f"Missing expected top-level section: {section}"


def test_load_missing_config_raises():
    with pytest.raises(ConfigError):
        load_config("configs/does_not_exist.yaml")


def test_resolve_path_relative_to_project_root():
    resolved = resolve_path("data/raw")
    assert resolved.is_absolute()
    assert resolved.name == "raw"
