"""The YAML files are read strictly, and wrong values are errors."""

import dataclasses

import pytest

from cosmo_abi.config import PROJECT_ROOT, Paths, parse_key_values, split_sections
from cosmo_abi.simulator import SimulatorConfig


def test_values_and_overrides():
    config = SimulatorConfig.from_yaml(noise_sigma=0.1)
    assert (config.n_k, config.noise_sigma) == (256, 0.1)
    with pytest.raises(dataclasses.FrozenInstanceError):
        config.n_k = 100


def test_yaml_round_trip(tmp_path):
    config = SimulatorConfig.from_yaml(n_k=32)
    config.to_yaml(tmp_path / "copy.yaml")
    assert SimulatorConfig.from_yaml(tmp_path / "copy.yaml") == config


def test_unknown_missing_and_bad_values_are_errors(tmp_path):
    with pytest.raises(ValueError, match="noise_sgima"):
        SimulatorConfig.from_yaml(noise_sgima=0.1)
    (tmp_path / "short.yaml").write_text("n_k: 256\n")
    with pytest.raises(ValueError, match="missing keys"):
        SimulatorConfig.from_yaml(tmp_path / "short.yaml")
    with pytest.raises(ValueError, match="noise_sigma"):
        SimulatorConfig.from_yaml(noise_sigma=-1)


def test_paths_are_absolute():
    assert Paths.from_yaml().original_data == PROJECT_ROOT / "data" / "original"


def test_command_line_changes():
    changes = parse_key_values(["model.permutation=null", "epochs=2", "model.summary_filters=[8, 8, 8]"])
    assert split_sections(changes, ("model", "training"), "training") == {
        "model": {"permutation": None, "summary_filters": [8, 8, 8]}, "training": {"epochs": 2}}
    with pytest.raises(ValueError, match="KEY=VALUE"):
        parse_key_values(["epochs"])
    with pytest.raises(ValueError, match="unknown section"):
        split_sections({"modle.depth": 4}, ("model", "training"), "training")
