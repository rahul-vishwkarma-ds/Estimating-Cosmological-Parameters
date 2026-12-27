"""
networks.py
===========
The two networks of neural posterior estimation.

    summary network     CNNSummaryNet: spectrum (256, 1) -> summary_dim numbers
    inference network   coupling flow: p(H0, Omega_m, n_s | summary)
"""

from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar

import bayesflow as bf
import keras

from cosmo_abi.config import CONFIG_DIR, YamlConfig

COUPLING_TRANSFORMS = ("affine", "spline")
PERMUTATIONS = ("random", "orthogonal", "swap", None)


@dataclass(frozen=True)
class ModelConfig(YamlConfig):
    """Summary and inference network (configs/model.yaml)."""

    default_path: ClassVar[Path] = CONFIG_DIR / "model.yaml"

    summary_dim: int
    summary_filters: tuple[int, ...]
    kernel_size: int
    coupling_transform: str
    depth: int
    permutation: str | None
    use_actnorm: bool
    subnet_widths: tuple[int, ...]

    def __post_init__(self):
        # Checked here because BayesFlow silently ignores options it does not know.
        if self.coupling_transform not in COUPLING_TRANSFORMS:
            raise ValueError(f"coupling_transform must be one of {COUPLING_TRANSFORMS}, "
                             f"got {self.coupling_transform!r}")
        if self.permutation not in PERMUTATIONS:
            raise ValueError(f"permutation must be one of {PERMUTATIONS}, got {self.permutation!r}")
        if len(self.summary_filters) != 3:
            raise ValueError(f"summary_filters needs 3 values, got {self.summary_filters}")
        if self.depth < 1:
            raise ValueError(f"depth must be >= 1, got {self.depth}")


class CNNSummaryNet(keras.Model):
    """1D CNN: 3 convolutions with max pooling between them, global average pooling, dense layer."""

    def __init__(self, latent_dim=32, filters=(32, 64, 32), kernel_size=3):
        super().__init__()
        self.latent_dim = latent_dim
        self.filters = tuple(filters)
        self.kernel_size = kernel_size

        def conv(n):
            return keras.layers.Conv1D(n, kernel_size=kernel_size, activation="relu", padding="same")

        # The attribute names are the names under which the weights are saved: do not rename them.
        self.conv1 = conv(self.filters[0])
        self.pool1 = keras.layers.MaxPooling1D(pool_size=2)
        self.conv2 = conv(self.filters[1])
        self.pool2 = keras.layers.MaxPooling1D(pool_size=2)
        self.conv3 = conv(self.filters[2])
        self.global_pool = keras.layers.GlobalAveragePooling1D()
        self.dense = keras.layers.Dense(latent_dim, activation="relu")

    def build(self, input_shape):
        self.call(keras.ops.zeros(input_shape))   # creates the weights of all layers
        super().build(input_shape)

    def call(self, x):
        x = self.pool1(self.conv1(x))
        x = self.pool2(self.conv2(x))
        return self.dense(self.global_pool(self.conv3(x)))

    def compute_metrics(self, summary_variables, stage=None):
        """Called by BayesFlow in every training step; this network has no loss of its own."""
        return {"outputs": self(summary_variables)}

    def compute_output_shape(self, input_shape):
        return (input_shape[0], self.latent_dim)

    def get_config(self):
        return {"latent_dim": self.latent_dim, "filters": list(self.filters),
                "kernel_size": self.kernel_size}

    @classmethod
    def from_config(cls, config):
        # The models of experiments/01 and 02 recorded latent_dim only: the rest are the defaults.
        return cls(**{k: config[k] for k in ("latent_dim", "filters", "kernel_size") if k in config})


def build_summary_network(cfg):
    return CNNSummaryNet(cfg.summary_dim, cfg.summary_filters, cfg.kernel_size)


def build_inference_network(cfg):
    return bf.networks.CouplingFlow(
        depth=cfg.depth, transform=cfg.coupling_transform, permutation=cfg.permutation,
        use_actnorm=cfg.use_actnorm, subnet_kwargs={"widths": tuple(cfg.subnet_widths)})
