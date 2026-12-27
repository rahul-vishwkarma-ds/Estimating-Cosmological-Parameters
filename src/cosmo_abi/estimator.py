"""
estimator.py
============
Neural posterior estimation as one object, used like a fitted model in statistics:

    estimator = PosteriorEstimator(ModelConfig.from_yaml(), TrainingConfig.from_yaml(epochs=2))
    history = estimator.fit(training_data, validation_data)
    draws = estimator.sample(test_data, num_samples=1000)    # {"H0": (n, 1000, 1), ...}
    estimator.save("model.keras")
    estimator = PosteriorEstimator.load("model.keras")
"""

from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar

import bayesflow as bf
import keras
import numpy as np
from keras.src.backend.common import global_state  # no public way to restart the generator

from cosmo_abi.config import CONFIG_DIR, YamlConfig
from cosmo_abi.networks import CNNSummaryNet, build_inference_network, build_summary_network
from cosmo_abi.simulator import SPECTRUM

STANDARDIZE = ("summary_variables", "inference_variables")


@dataclass(frozen=True)
class TrainingConfig(YamlConfig):
    """Inputs and optimizer (configs/training.yaml)."""

    default_path: ClassVar[Path] = CONFIG_DIR / "training.yaml"

    inference_variables: tuple[str, ...]
    standardize: tuple[str, ...]
    batch_size: int
    epochs: int
    patience: int | None   # None: no early stopping
    initial_lr: float
    warmup_fraction: float
    clipnorm: float

    def __post_init__(self):
        if not self.inference_variables:
            raise ValueError("inference_variables must not be empty")
        if not set(self.standardize) <= set(STANDARDIZE):
            raise ValueError(f"standardize takes {STANDARDIZE}, got {self.standardize}")
        if self.batch_size < 1 or self.epochs < 1:
            raise ValueError(f"batch_size and epochs must be >= 1, got {self.batch_size}, {self.epochs}")
        if self.patience is not None and self.patience < 1:
            raise ValueError(f"patience must be >= 1 or null, got {self.patience}")
        if self.initial_lr <= 0:
            raise ValueError(f"initial_lr must be > 0, got {self.initial_lr}")
        if not 0 <= self.warmup_fraction < 1:
            raise ValueError(f"warmup_fraction must be in [0, 1), got {self.warmup_fraction}")


def set_seed(seed):
    """Seed Python, NumPy and Keras (initial weights, permutations, shuffling, posterior draws).

    Keras keeps one global random generator, made on first use, and set_random_seed does not restart
    it. BayesFlow draws the random permutations of the flow from it, so without the second step the
    result would depend on what ran before (e.g. on loading a model).
    """
    keras.utils.set_random_seed(seed)
    global_state.set_global_attribute("global_seed_generator", None)   # made again from the new seed


def build_adapter(cfg):
    """Names in the data -> names BayesFlow expects."""
    return (bf.Adapter()
            .concatenate(list(cfg.inference_variables), into="inference_variables")
            .rename(SPECTRUM, "summary_variables"))


def build_optimizer(cfg, steps_per_epoch):
    """Adam with warm-up, cosine decay and gradient clipping (the default of bf.BasicWorkflow)."""
    total_steps = cfg.epochs * steps_per_epoch
    warmup_steps = int(cfg.warmup_fraction * total_steps)
    schedule = keras.optimizers.schedules.CosineDecay(
        initial_learning_rate=0.1 * cfg.initial_lr, warmup_target=cfg.initial_lr,
        warmup_steps=warmup_steps, decay_steps=total_steps - warmup_steps, alpha=0)
    return keras.optimizers.Adam(schedule, clipnorm=cfg.clipnorm)


class PosteriorEstimator:
    """Amortized posterior p(H0, Omega_m, n_s | spectrum): CNN summary network + coupling flow.

    summary_network: start from this (trained) summary network instead of a new one. The spline runs
    of the report do this: they continue with the summary network of the affine run.
    """

    def __init__(self, model_cfg, train_cfg, summary_network=None):
        self.train_cfg = train_cfg
        self.approximator = bf.ContinuousApproximator(
            summary_network=summary_network or build_summary_network(model_cfg),
            inference_network=build_inference_network(model_cfg),
            adapter=build_adapter(train_cfg),
            standardize=list(train_cfg.standardize))

    @property
    def summary_network(self):
        return self.approximator.summary_network

    def fit(self, training_data, validation_data, **kwargs):
        """Train for cfg.epochs epochs, with cfg.patience at most: then training stops early and the
        weights of the epoch with the lowest validation loss are kept. Returns the losses,
        {"loss": [...], "val_loss": [...]}. kwargs go to keras fit, e.g. verbose=2."""
        cfg, adapter = self.train_cfg, self.approximator.adapter
        train = bf.OfflineDataset(training_data, batch_size=cfg.batch_size, adapter=adapter)
        validation = bf.OfflineDataset(validation_data, batch_size=cfg.batch_size, adapter=adapter)
        self.approximator.compile(optimizer=build_optimizer(cfg, train.num_batches))
        callbacks = [] if cfg.patience is None else [
            keras.callbacks.EarlyStopping("val_loss", patience=cfg.patience, restore_best_weights=True)]
        history = self.approximator.fit(dataset=train, validation_data=validation, epochs=cfg.epochs,
                                        callbacks=callbacks, **kwargs)
        return {name: [float(value) for value in values] for name, values in history.history.items()}

    def sample(self, data, num_samples=1000, batch_size=100):
        """Posterior draws for every spectrum in data["log_P_k_noisy"], shape (n, n_k, 1):
        {parameter: (n, num_samples, 1)}. batch_size spectra at a time, to limit the memory.
        Call set_seed before load() to repeat the same draws."""
        spectra = data[SPECTRUM]
        batches = [self.approximator.sample(num_samples=num_samples,
                                            conditions={SPECTRUM: spectra[start:start + batch_size]})
                   for start in range(0, len(spectra), batch_size)]
        return {name: np.concatenate([batch[name] for batch in batches]) for name in batches[0]}

    def log_prob(self, data):
        """Log posterior density of the true parameters in `data`, shape (n,)."""
        return np.asarray(self.approximator.log_prob(data))

    def save(self, path):
        self.approximator.save(path)

    @classmethod
    def load(cls, path):
        """A saved estimator, ready to sample (use the BayesFlow version it was trained with)."""
        estimator = cls.__new__(cls)   # skip __init__: the networks come from the file
        estimator.train_cfg = None
        estimator.approximator = keras.saving.load_model(
            path, custom_objects={"CNNSummaryNet": CNNSummaryNet})
        return estimator
