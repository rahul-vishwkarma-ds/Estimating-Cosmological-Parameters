"""The estimator on small random data: settings arrive in BayesFlow, saving and loading keep the model."""

import keras
import numpy as np
import pytest

from cosmo_abi.estimator import PosteriorEstimator, TrainingConfig, set_seed
from cosmo_abi.evaluation import compute_metrics, save_diagnostics, save_loss_plot
from cosmo_abi.networks import ModelConfig


@pytest.fixture(scope="module")
def data():
    rng = np.random.default_rng(0)
    theta = {"H0": rng.uniform(30, 100, (40, 1)), "Omega_m": rng.uniform(0.1, 0.6, (40, 1)),
             "n_s": rng.uniform(0.8, 1.5, (40, 1))}
    return {**theta, "log_P_k_noisy": rng.normal(size=(40, 32, 1)) + theta["n_s"][:, None]}


@pytest.fixture(scope="module")
def estimator(data, eager):
    set_seed(1)
    model_cfg = ModelConfig.from_yaml(depth=2, subnet_widths=(16, 16), summary_dim=8, permutation="swap")
    estimator = PosteriorEstimator(model_cfg, TrainingConfig.from_yaml(epochs=2, batch_size=20))
    history = estimator.fit(data, data, verbose=0)
    assert len(history["loss"]) == len(history["val_loss"]) == 2
    return estimator


def test_settings_reach_the_networks(estimator):
    flow = estimator.approximator.inference_network
    kinds = [type(layer).__name__ for layer in flow.invertible_layers]
    assert kinds == ["ActNorm", "Swap", "DualCoupling"] * 2
    assert flow.subnet_kwargs == {"widths": (16, 16)}
    assert estimator.summary_network.latent_dim == 8


def test_seed_restarts_the_global_keras_generator():
    """set_random_seed alone does not; the random permutations of the flow would then not repeat."""
    first, second = [], []
    for draws in (first, second):
        set_seed(7)
        draws.extend(np.asarray(keras.random.uniform((3,))))
    assert first == second


def test_save_and_load_give_the_same_posterior(estimator, data, tmp_path):
    estimator.save(tmp_path / "model.keras")
    loaded = PosteriorEstimator.load(tmp_path / "model.keras")
    np.testing.assert_allclose(loaded.log_prob(data), estimator.log_prob(data), rtol=1e-5)


def test_draws_repeat_with_the_seed_and_can_be_evaluated(estimator, data, tmp_path):
    estimator.save(tmp_path / "model.keras")
    draws = []
    for _ in range(2):
        set_seed(3)
        draws.append(PosteriorEstimator.load(tmp_path / "model.keras").sample(data, num_samples=20))
    assert draws[0]["H0"].shape == (40, 20, 1)
    np.testing.assert_array_equal(draws[0]["H0"], draws[1]["H0"])

    metrics = compute_metrics(draws[0], data)
    assert set(metrics) == {"correlation", "nrmse", "calibration_error", "contraction"}
    assert set(metrics["nrmse"]) == {"H0", "Omega_m", "n_s"}
    save_diagnostics(draws[0], data, tmp_path)
    save_loss_plot({"loss": [2.0, 1.0], "val_loss": [2.1, 1.2]}, tmp_path / "loss.png")
    assert (tmp_path / "recovery.png").exists() and (tmp_path / "loss.png").exists()


def test_patience_stops_early_and_keeps_the_best_weights(data, eager):
    set_seed(1)
    model_cfg = ModelConfig.from_yaml(depth=1, subnet_widths=(8,), summary_dim=4, permutation="swap")
    # a much too high learning rate: the validation loss soon stops improving
    train_cfg = TrainingConfig.from_yaml(epochs=40, patience=2, batch_size=20, initial_lr=0.5)
    estimator = PosteriorEstimator(model_cfg, train_cfg)
    losses = estimator.fit(data, data, verbose=0)["val_loss"]
    best = int(np.argmin(losses))
    assert len(losses) == best + 1 + 2 < 40
    assert -np.mean(estimator.log_prob(data)) == pytest.approx(losses[best], rel=0.05)
    with pytest.raises(ValueError, match="patience"):
        TrainingConfig.from_yaml(patience=0)


def test_options_bayesflow_would_ignore_are_errors():
    with pytest.raises(ValueError, match="permutation"):      # the original notebook used "shuffle"
        ModelConfig.from_yaml(permutation="shuffle")
    with pytest.raises(ValueError, match="num_coupling_layers"):
        ModelConfig.from_yaml(num_coupling_layers=12)
