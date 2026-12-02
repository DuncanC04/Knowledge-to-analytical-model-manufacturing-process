"""Load a study configuration with paths relative to its project."""

from pathlib import Path

import yaml


def load_config(path: Path) -> dict:
    with path.open(encoding="utf-8") as stream:
        config = yaml.safe_load(stream)
    if not isinstance(config, dict):
        raise ValueError("Expected a YAML mapping")
    base_file = config.pop("base", None)
    if base_file is None:
        return config
    base = load_config(path.with_name(base_file))
    for name, value in config.items():
        if isinstance(value, dict) and isinstance(base.get(name), dict):
            base[name].update(value)
        else:
            base[name] = value
    return base
