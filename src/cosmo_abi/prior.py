"""
prior.py
========
Independent uniform priors on the cosmological parameters, read from configs/prior.yaml.

    from cosmo_abi.prior import load_prior, sample_prior
    prior = load_prior()                                     # {"H0": ParameterPrior(...), ...}
    theta = sample_prior(prior, np.random.default_rng(42))   # {"H0": 84.1, "Omega_m": ..., "n_s": ...}
"""

from dataclasses import dataclass

import numpy as np
import yaml

from cosmo_abi.config import CONFIG_DIR

DEFAULT_PRIOR_CONFIG = CONFIG_DIR / "prior.yaml"


@dataclass(frozen=True)
class ParameterPrior:
    """x ~ U(low, high) for one parameter."""

    name: str
    low: float
    high: float

    def __post_init__(self):
        if not self.low < self.high:
            raise ValueError(f"{self.name}: low ({self.low}) must be smaller than high ({self.high})")

    def sample(self, rng, size=None):
        """One value (size=None) or an array of `size` values."""
        return rng.uniform(self.low, self.high, size)

    def density(self, x):
        """Prior density at x."""
        x = np.asarray(x)
        return np.where((x >= self.low) & (x <= self.high), 1 / (self.high - self.low), 0.0)


def load_prior(path=DEFAULT_PRIOR_CONFIG, changes=None):
    """{name: ParameterPrior} in the order of the file.
    changes, e.g. {"H0": {"low": 50}}, replace single values."""
    with open(path) as f:
        specs = yaml.safe_load(f)["parameters"]
    for name, values in (changes or {}).items():
        if name not in specs:
            raise ValueError(f"prior change for unknown parameter {name!r}; known: {list(specs)}")
        specs[name] = {**specs[name], **values}
    return {name: ParameterPrior(name=name, **spec) for name, spec in specs.items()}


def prior_record(prior):
    """The prior as plain values, for simulation_info.json."""
    return {name: {"low": p.low, "high": p.high} for name, p in prior.items()}


def sample_prior(prior, rng, size=None):
    """Draw every parameter once (size=None) or `size` times, in the order of the prior."""
    return {name: p.sample(rng, size) for name, p in prior.items()}
