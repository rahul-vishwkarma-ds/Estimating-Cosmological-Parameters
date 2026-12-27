import numpy as np
import pytest

from cosmo_abi.datasets import SPLITS, load_info, load_split, save_splits
from cosmo_abi.prior import ParameterPrior, load_prior, sample_prior


def test_prior_samples_lie_in_bounds_and_repeat_with_the_seed():
    prior = load_prior()
    assert list(prior) == ["H0", "Omega_m", "n_s"]
    first, second = (sample_prior(prior, np.random.default_rng(1), size=1000) for _ in range(2))
    for name, p in prior.items():
        assert p.low <= first[name].min() < first[name].max() <= p.high
        np.testing.assert_array_equal(first[name], second[name])


def test_prior_changes_and_errors():
    assert load_prior(changes={"H0": {"low": 50}})["H0"] == ParameterPrior("H0", 50, 100.0)
    with pytest.raises(ValueError, match="unknown parameter"):
        load_prior(changes={"h0": {"low": 50}})
    with pytest.raises(ValueError, match="smaller"):
        ParameterPrior("H0", 100, 30)


def test_splits_keep_every_spectrum_once(tmp_path):
    save_splits({"H0": np.arange(10)[:, None]}, dict(zip(SPLITS, (6, 3, 1), strict=True)), tmp_path)
    parts = [load_split(tmp_path, split)["H0"] for split in SPLITS]
    assert [len(part) for part in parts] == [6, 3, 1]
    np.testing.assert_array_equal(np.concatenate(parts).ravel(), np.arange(10))
    assert len(load_split(tmp_path, "training", max_n=2)["H0"]) == 2
    assert load_info(tmp_path) == {}


def test_missing_data_is_a_clear_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="test_data"):
        load_split(tmp_path, "test")
    with pytest.raises(ValueError, match="split must be"):
        load_split(tmp_path, "train")
