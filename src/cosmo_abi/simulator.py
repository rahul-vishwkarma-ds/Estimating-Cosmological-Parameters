"""
simulator.py
============
The forward model as one object: cosmological parameters -> noisy matter power spectrum.

    y = log10 P(k; H0, Omega_m, n_s) + eps,   eps ~ N(0, noise_sigma^2) independently for each k

    from cosmo_abi.simulator import PowerSpectrumSimulator
    sim = PowerSpectrumSimulator.from_yaml(seed=42)
    theta = {"H0": 67.4, "Omega_m": 0.315, "n_s": 0.965}   # Planck 2018
    sim.clean_spectrum(theta)     # (256,)     log10 P(k) without noise
    sim.simulate(theta)           # (256, 1)   one network input
    sim.sample(100)               # batch: parameters (100, 1), "log_P_k_noisy" (100, 256, 1)

One spectrum takes CAMB seconds, not milliseconds: scripts/simulate.py runs it in parallel.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar

import camb
import numpy as np

from cosmo_abi.config import CONFIG_DIR, YamlConfig
from cosmo_abi.prior import DEFAULT_PRIOR_CONFIG, load_prior, sample_prior

SPECTRUM = "log_P_k_noisy"   # name of the spectra in every data set


@dataclass(frozen=True)
class SimulatorConfig(YamlConfig):
    """Settings of the simulator (configs/simulator.yaml)."""

    default_path: ClassVar[Path] = CONFIG_DIR / "simulator.yaml"

    omega_b: float
    redshift: float
    nonlinear: bool
    log10_k_min: float
    log10_k_max: float
    n_k: int
    noise_sigma: float

    def __post_init__(self):
        if not self.log10_k_min < self.log10_k_max:
            raise ValueError("log10_k_min must be smaller than log10_k_max")
        if self.n_k < 2:
            raise ValueError(f"n_k must be >= 2, got {self.n_k}")
        if self.noise_sigma < 0:
            raise ValueError(f"noise_sigma must be >= 0, got {self.noise_sigma}")
        if self.omega_b <= 0:
            raise ValueError(f"omega_b must be > 0, got {self.omega_b}")


class PowerSpectrumSimulator:
    """Noisy log10 matter power spectra from CAMB.

    config: SimulatorConfig
    prior:  {name: ParameterPrior} from cosmo_abi.prior.load_prior
    seed:   int or None (None: fresh randomness; int: the same spectra every time)
    """

    def __init__(self, config, prior, seed=None):
        self.config = config
        self.prior = prior
        self.k = np.logspace(config.log10_k_min, config.log10_k_max, config.n_k)   # h/Mpc
        self.rng = np.random.default_rng(seed)

    @classmethod
    def from_yaml(cls, config_path=None, prior_path=DEFAULT_PRIOR_CONFIG, seed=None,
                  simulator_changes=None, prior_changes=None):
        """Simulator from the config files, with optional changes, e.g.
        simulator_changes={"noise_sigma": 0.1}, prior_changes={"H0": {"low": 50}}."""
        return cls(SimulatorConfig.from_yaml(config_path, **(simulator_changes or {})),
                   load_prior(prior_path, prior_changes), seed=seed)

    def __repr__(self):
        c = self.config
        return (f"PowerSpectrumSimulator(n_k={c.n_k}, log10_k=[{c.log10_k_min}, {c.log10_k_max}], "
                f"noise_sigma={c.noise_sigma})")

    def reseed(self, seed):
        """Restart the random generator (int or np.random.SeedSequence)."""
        self.rng = np.random.default_rng(seed)

    def clean_spectrum(self, theta):
        """log10 P(k) without noise, shape (n_k,); P in (Mpc/h)^3."""
        c = self.config
        h = theta["H0"] / 100
        k_max = max(self.k)
        params = camb.CAMBparams()
        params.set_cosmology(H0=theta["H0"], ombh2=c.omega_b * h**2,
                             omch2=(theta["Omega_m"] - c.omega_b) * h**2)
        params.InitPower.set_params(ns=theta["n_s"])
        params.set_matter_power(redshifts=[c.redshift], kmax=k_max)
        power = camb.get_matter_power_interpolator(params, nonlinear=c.nonlinear, kmax=k_max)
        return np.log10(power.P(c.redshift, self.k))

    def simulate(self, theta):
        """One noisy spectrum as network input, shape (n_k, 1)."""
        noise = self.rng.normal(0, self.config.noise_sigma, self.config.n_k)
        return (self.clean_spectrum(theta) + noise)[:, None]

    def sample(self, batch_size):
        """Draw parameters from the prior and simulate a spectrum for each."""
        thetas = sample_prior(self.prior, self.rng, size=batch_size)
        spectra = [self.simulate({name: values[i] for name, values in thetas.items()})
                   for i in range(batch_size)]
        batch = {name: values[:, None] for name, values in thetas.items()}
        batch[SPECTRUM] = np.stack(spectra)
        return batch
