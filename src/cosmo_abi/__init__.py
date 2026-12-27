"""
cosmo_abi
=========
Estimating cosmological parameters from galaxy power spectra with amortized Bayesian inference.

    config       YAML files <-> read-only config objects, project folders
    prior        ParameterPrior: the uniform priors
    simulator    PowerSpectrumSimulator: parameters -> noisy log10 P(k) (CAMB)
    datasets     load and save training, validation and test data
    networks     CNNSummaryNet and the coupling flow
    estimator    PosteriorEstimator: build, fit, sample, save, load
    evaluation   metrics and diagnostic plots
    experiments  HypothesisPlan and Run: plans, run folders and what is recorded in them
    plotting     prior and spectrum plots
"""

import os

# Keras backend of this project (the saved models were trained with it). Must be set before keras is
# first imported. setdefault: an explicitly set KERAS_BACKEND still takes priority.
os.environ.setdefault("KERAS_BACKEND", "tensorflow")

__version__ = "0.1.0"
