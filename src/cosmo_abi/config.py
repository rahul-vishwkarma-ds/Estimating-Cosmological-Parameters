"""
config.py
=========
Settings live in configs/*.yaml; each file is read into one read-only object (a frozen dataclass).

    from cosmo_abi.config import Paths
    Paths.from_yaml().experiments_dir

A config class inherits from YamlConfig and gets from_yaml (with overrides) and to_yaml:

    ModelConfig.from_yaml(depth=4)      # configs/model.yaml, but 4 coupling layers
"""

from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import ClassVar

import yaml

# src/cosmo_abi/config.py -> parents[0] = cosmo_abi, [1] = src, [2] = project root
PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = PROJECT_ROOT / "configs"


@dataclass(frozen=True)
class YamlConfig:
    """Base class: a flat YAML file <-> a frozen dataclass. Subclasses set default_path."""

    default_path: ClassVar[Path]

    @classmethod
    def from_yaml(cls, path=None, **overrides):
        """Read the file (default: default_path); keyword overrides replace its values.
        Lists become tuples. Unknown keys (typos) and missing keys are errors."""
        path = Path(path or cls.default_path)
        values = {**(yaml.safe_load(path.read_text()) or {}), **overrides}
        names = {field.name for field in fields(cls)}
        if set(values) != names:
            raise ValueError(f"{path}: unknown keys {sorted(set(values) - names)}, "
                             f"missing keys {sorted(names - set(values))}")
        return cls(**{k: tuple(v) if isinstance(v, list) else v for k, v in values.items()})

    def to_dict(self):
        """The settings as plain values (tuples as lists), e.g. for a JSON record."""
        return {k: list(v) if isinstance(v, tuple) else v for k, v in asdict(self).items()}

    def to_yaml(self, path):
        """Write the settings actually used, overrides included; from_yaml(path) gives them back."""
        Path(path).write_text(yaml.safe_dump(self.to_dict(), sort_keys=False))


@dataclass(frozen=True)
class Paths(YamlConfig):
    """Project folders (configs/paths.yaml), as absolute paths."""

    default_path: ClassVar[Path] = CONFIG_DIR / "paths.yaml"

    original_data: Path
    sim_dir: Path
    experiments_dir: Path

    def __post_init__(self):
        for field in fields(self):   # object.__setattr__: the only way to set a frozen field
            object.__setattr__(self, field.name, PROJECT_ROOT / getattr(self, field.name))


def parse_key_values(items):
    """["model.depth=4", "epochs=2"] -> {"model.depth": 4, "epochs": 2}. Values are read as YAML."""
    values = {}
    for item in items or []:
        key, sep, value = item.partition("=")
        if not sep or not key:
            raise ValueError(f"expected KEY=VALUE, got {item!r}")
        values[key] = yaml.safe_load(value)
    return values


def split_sections(changes, sections, default):
    """{"model.depth": 4, "epochs": 2} -> {"model": {"depth": 4}, "training": {"epochs": 2}} for
    sections ("model", "training") and default "training" (keys without a section)."""
    split = {section: {} for section in sections}
    for key, value in changes.items():
        section, sep, name = key.partition(".")
        if not sep:
            section, name = default, key
        if section not in split:
            raise ValueError(f"unknown section {section!r} in {key!r}; known: {sorted(split)}")
        split[section][name] = value
    return split
