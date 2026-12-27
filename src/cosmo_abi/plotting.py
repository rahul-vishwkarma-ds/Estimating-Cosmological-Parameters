"""
plotting.py
===========
Plots of the prior, of simulated spectra and of the training loss. Each function returns the figure.
"""

import matplotlib.pyplot as plt
import numpy as np

LABELS = {"H0": r"$H_0$", "Omega_m": r"$\Omega_m$", "n_s": r"$n_s$"}


def plot_prior(prior):
    """Density of every prior, side by side."""
    figure, axes = plt.subplots(1, len(prior), figsize=(5 * len(prior), 3.5), squeeze=False)
    for axis, (name, p) in zip(axes[0], prior.items(), strict=True):
        margin = 0.15 * (p.high - p.low)
        x = np.linspace(p.low - margin, p.high + margin, 1000)
        axis.plot(x, p.density(x), lw=2)
        axis.fill_between(x, 0, p.density(x), alpha=0.3)
        axis.set(xlabel=LABELS.get(name, name), ylabel="density", title=f"U({p.low:g}, {p.high:g})")
    figure.tight_layout()
    return figure


def plot_spectrum(k, clean, noisy):
    """One spectrum, log10 P(k) against log10 k, without and with noise."""
    figure, axis = plt.subplots(figsize=(7, 4.5))
    axis.plot(np.log10(k), np.ravel(noisy), alpha=0.6, label="with noise")
    axis.plot(np.log10(k), np.ravel(clean), label="without noise")
    axis.set(xlabel=r"$\log_{10} k$  [$h$/Mpc]", ylabel=r"$\log_{10} P(k)$  [(Mpc/$h$)$^3$]")
    axis.legend()
    axis.grid(alpha=0.3)
    figure.tight_layout()
    return figure


def plot_losses(histories):
    """Validation loss (solid) and training loss (dotted) of one or more runs, {label: history}."""
    figure, axis = plt.subplots(figsize=(8, 4))
    for label, history in histories.items():
        epochs = np.arange(1, len(history["loss"]) + 1)
        line, = axis.plot(epochs, history["val_loss"], label=label)
        axis.plot(epochs, history["loss"], ls=":", color=line.get_color())
    axis.set(xlabel="epoch", ylabel="negative log-likelihood")
    axis.legend(title="validation (dotted: training)")
    axis.grid(alpha=0.3)
    figure.tight_layout()
    return figure
