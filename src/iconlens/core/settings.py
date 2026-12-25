"""Defaults for detection and standalone training. CLI flags take precedence."""

import tomllib
from pathlib import Path

_package = Path(__file__).resolve().parents[1]
ROOT = _package if (_package / "configs/defaults.toml").is_file() else _package.parents[1]


def load_settings(root):
    with (root / "configs/defaults.toml").open("rb") as config:
        settings = tomllib.load(config)
    local = root / "configs/local.toml"
    if local.is_file():
        with local.open("rb") as config:
            overrides = tomllib.load(config)
        settings["paths"].update(overrides.get("paths", {}))
    return settings


defaults = load_settings(ROOT)

INFERENCE = defaults["inference"]
TRAINING = defaults["training"]
