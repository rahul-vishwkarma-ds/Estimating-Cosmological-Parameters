"""
evaluation.py
=============
How good are the posteriors on simulated test spectra, where the true parameters are known?
All plots are the ones of BayesFlow (bf.diagnostics.plots), with the settings of the original notebook.

    draws = estimator.sample(test_data, num_samples=1000)
    metrics = compute_metrics(draws, test_data)      # {"correlation": {"H0": 0.98, ...}, ...}
    save_diagnostics(draws, test_data, out_dir)      # calibration_ecdf.png, recovery.png, ...
    save_loss_plot(history, out_dir / "loss.png")     # history: {"loss": [...], "val_loss": [...]}
"""

from dataclasses import dataclass
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from typing import ClassVar

import bayesflow as bf
import matplotlib.pyplot as plt
import numpy as np

from cosmo_abi.config import CONFIG_DIR, YamlConfig

FIGURE = {"figsize": (15, 3), "label_fontsize": 12}   # the figures of the report

# name -> BayesFlow plot; each shows all parameters
PLOTS = {
    # calibration: rank ECDF minus uniform ECDF; inside the band = calibrated
    "calibration_ecdf": partial(bf.diagnostics.plots.calibration_ecdf, difference=True,
                                legend_fontsize=8, **FIGURE),
    "recovery": partial(bf.diagnostics.plots.recovery, **FIGURE),        # estimate vs true value
    "z_score_contraction": partial(bf.diagnostics.plots.z_score_contraction, **FIGURE),
}
# name -> BayesFlow metric; one value per parameter
METRICS = {
    "nrmse": bf.diagnostics.metrics.root_mean_squared_error,         # error / prior range; 0 = best
    "calibration_error": bf.diagnostics.metrics.calibration_error,   # 0 = perfectly calibrated
    "contraction": bf.diagnostics.metrics.posterior_contraction,     # 1 - post. var / prior var; 1 = best
}


@dataclass(frozen=True)
class EvaluationConfig(YamlConfig):
    """Posterior draws and their seed (configs/evaluation.yaml)."""

    default_path: ClassVar[Path] = CONFIG_DIR / "evaluation.yaml"

    num_samples: int
    seed: int | None

    def __post_init__(self):
        if self.num_samples < 1:
            raise ValueError(f"num_samples must be >= 1, got {self.num_samples}")


def correlation(draws, truth):
    """Correlation of posterior mean and true value, {parameter: r}: the number in the report."""
    return {name: float(np.corrcoef(np.mean(values, axis=1).ravel(), np.ravel(truth[name]))[0, 1])
            for name, values in draws.items()}


def compute_metrics(draws, truth, seed=0):
    """{metric: {parameter: value}}. The NRMSE of BayesFlow draws from NumPy's global random
    state; it is seeded here and restored afterwards, so the numbers are reproducible."""
    targets = {name: truth[name] for name in draws}
    metrics = {"correlation": correlation(draws, truth)}
    state = np.random.get_state()
    np.random.seed(seed)
    try:
        for name, metric in METRICS.items():
            result = metric(estimates=draws, targets=targets)
            metrics[name] = {parameter: float(value) for parameter, value
                             in zip(result["variable_names"], np.ravel(result["values"]), strict=True)}
    finally:
        np.random.set_state(state)
    return metrics


def save_diagnostics(draws, truth, out_dir):
    """Save the diagnostic plots into out_dir."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    targets = {name: truth[name] for name in draws}
    for name, plot in PLOTS.items():
        figure = plot(estimates=draws, targets=targets)
        figure.savefig(out_dir / f"{name}.png", dpi=150, bbox_inches="tight")
        plt.close(figure)


def save_loss_plot(history, path):
    """Save BayesFlow's plot of the training and validation loss; history as in history.json."""
    # BayesFlow expects the History object of Keras, whose losses are in its attribute `history`
    figure = bf.diagnostics.plots.loss(SimpleNamespace(history=history), **FIGURE)
    figure.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(figure)
