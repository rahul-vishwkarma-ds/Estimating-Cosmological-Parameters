"""The simulator gives exactly the numbers of the original notebook, and fits the data of the report."""

import camb
import numpy as np
import pytest
import simulate
from original_notebook import run_cells

from cosmo_abi.config import Paths
from cosmo_abi.datasets import SPLITS, load_split
from cosmo_abi.prior import load_prior, sample_prior
from cosmo_abi.simulator import SPECTRUM, PowerSpectrumSimulator


def test_prior_is_identical_to_the_notebook():
    original = run_cells([17], np=np)["prior"](seed=5)
    assert sample_prior(load_prior(), np.random.default_rng(5)) == original


def test_spectrum_is_identical_to_the_notebook():
    theta = {"H0": 67.4, "Omega_m": 0.315, "n_s": 0.965}
    original = run_cells([25], np=np, camb=camb)["likelihood"](**theta, seed=42)
    spectrum = PowerSpectrumSimulator.from_yaml(seed=42).simulate(theta)
    np.testing.assert_array_equal(spectrum, original[SPECTRUM])


@pytest.mark.parametrize("split", SPLITS)
def test_original_data_is_simulator_plus_noise(split):
    """The data was made without a seed, but data minus noiseless spectrum must be N(0, 0.2^2) noise."""
    data = load_split(Paths.from_yaml().original_data, split, max_n=1)
    simulator = PowerSpectrumSimulator.from_yaml()
    clean = simulator.clean_spectrum({name: float(data[name][0, 0]) for name in simulator.prior})
    noise = data[SPECTRUM][0, :, 0] - clean
    assert abs(noise.mean()) < 4 * 0.2 / np.sqrt(256)           # 4 standard errors
    assert noise.std() == pytest.approx(0.2, abs=4 * 0.2 / np.sqrt(512))


def test_simulated_data_does_not_depend_on_the_number_of_workers(monkeypatch):
    monkeypatch.setattr(simulate, "SPECTRA_PER_TASK", 1)
    one, two = (simulate.simulate(2, seed=3, workers=workers) for workers in (1, 2))
    assert one[SPECTRUM].shape == (2, 256, 1)
    assert not np.array_equal(one[SPECTRUM][0], one[SPECTRUM][1])
    for name in one:
        np.testing.assert_array_equal(one[name], two[name])
