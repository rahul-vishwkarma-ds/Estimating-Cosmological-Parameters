"""Splitting a simulation over several computers. A fake simulation replaces CAMB, which is slow."""

import json

import numpy as np
import pytest
import simulate

from cosmo_abi.config import Paths
from cosmo_abi.datasets import SPLITS, load_split


class FakePool:
    """Runs the tasks here and returns random numbers that depend on the seed of the task only."""

    def __init__(self, *args, **kwargs):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *args):
        pass

    def map(self, function, tasks):
        return [{"H0": np.random.default_rng(seed).normal(size=(size, 1))} for seed, size in tasks]


@pytest.fixture
def script(monkeypatch, tmp_path):
    """Call the script with arguments; the data goes to tmp_path."""
    paths = Paths(original_data=tmp_path, sim_dir=tmp_path, experiments_dir=tmp_path)
    monkeypatch.setattr(simulate, "ProcessPoolExecutor", FakePool)
    monkeypatch.setattr(simulate.Paths, "from_yaml", lambda: paths)

    def call(*args):
        monkeypatch.setattr("sys.argv", ["simulate.py", "--sizes", "19", "5", "6", *args])
        simulate.main()

    return call


def test_merged_parts_equal_one_simulation(script, tmp_path):
    script("--name", "whole", "--seed", "1")
    for part in ("1/3", "2/3", "3/3"):
        script("--name", "split", "--seed", "1", "--part", part)
    script("--name", "split", "--seed", "1", "--merge", "3")
    for split in SPLITS:
        np.testing.assert_array_equal(load_split(tmp_path / "split", split)["H0"],
                                      load_split(tmp_path / "whole", split)["H0"])
    assert json.loads((tmp_path / "split" / "simulation_info.json").read_text())["parts"] == 3


def test_parts_with_other_settings_are_not_merged(script):
    script("--name", "mixed", "--seed", "1", "--part", "1/2")
    script("--name", "mixed", "--seed", "2", "--part", "2/2")
    with pytest.raises(SystemExit, match="other settings"):
        script("--name", "mixed", "--seed", "1", "--merge", "2")
