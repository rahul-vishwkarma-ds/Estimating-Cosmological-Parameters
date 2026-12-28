"""Same seed, same data: the package trains to exactly the numbers of the original notebook."""

import json

import bayesflow as bf
import pytest
import tensorflow as tf
from original_notebook import run_cells

from cosmo_abi.config import PROJECT_ROOT, Paths
from cosmo_abi.datasets import load_split
from cosmo_abi.estimator import PosteriorEstimator, TrainingConfig, set_seed
from cosmo_abi.experiments import HypothesisPlan, Run, package_versions
from cosmo_abi.networks import ModelConfig

SHORT = {"epochs=200": "epochs=2"}
PLANS = [HypothesisPlan.from_folder(path.parent)
         for path in sorted((PROJECT_ROOT / "experiments").glob("*/hypothesis.yaml"))]


def test_training_is_identical_to_the_notebook(eager):
    data_dir = Paths.from_yaml().original_data
    data = {"training_data": load_split(data_dir, "training", 256),
            "validation_data": load_split(data_dir, "validation", 128)}
    plan, train_cfg = PLANS[0], TrainingConfig.from_yaml(epochs=2, patience=None)

    set_seed(1)   # cells 38, 40: adapter, CNN; 48-51: affine flow, workflow, training
    notebook = run_cells([38, 40, 48, 49, 51], SHORT, bf=bf, tf=tf, simulator=None, **data)
    set_seed(1)
    affine = PosteriorEstimator(ModelConfig.from_yaml(**plan.runs["r01_affine"].model), train_cfg)
    history = affine.fit(*data.values(), verbose=0)
    original = notebook["history_affine_CNN"].history
    assert history == {name: pytest.approx(original[name], rel=1e-6) for name in history}

    set_seed(2)   # cells 58-62: spline flow, which continues with the CNN trained above
    notebook = run_cells([58, 61, 62], SHORT, **notebook)
    set_seed(2)
    spline = PosteriorEstimator(ModelConfig.from_yaml(**plan.runs["r02_spline"].model), train_cfg,
                                summary_network=affine.summary_network)
    history = spline.fit(*data.values(), verbose=0)
    original = notebook["history_spline_CNN"].history
    assert history == {name: pytest.approx(original[name], rel=1e-6) for name in history}


@pytest.mark.parametrize("plan", PLANS, ids=lambda plan: plan.folder.name)
@pytest.mark.parametrize("label", ["r01_affine", "r02_spline"])
def test_saved_models_give_the_recorded_correlations(plan, label):
    if package_versions()["bayesflow"] != plan.bayesflow:
        pytest.skip(f"needs bayesflow=={plan.bayesflow}")
    run = Run(plan.folder / label)
    if not run.is_evaluated or not (PROJECT_ROOT / plan.data).is_dir():
        pytest.skip("not run yet, or its simulated data is not on this computer")
    from cosmo_abi.evaluation import correlation

    test_data = load_split(PROJECT_ROOT / plan.data, "test")
    set_seed(plan.seed)
    r = correlation(run.load_estimator().sample(test_data, num_samples=100), test_data)
    assert r == pytest.approx(run.metrics["correlation"], abs=0.01)


@pytest.mark.parametrize("name", ["affine", "spline"])
def test_reported_models_give_the_recorded_correlations(name):
    """archive/reported_models: trained with the cells of the notebook, on Kaggle."""
    from cosmo_abi.evaluation import correlation

    folder, version = PROJECT_ROOT / "archive" / "reported_models", package_versions()["bayesflow"]
    if not (folder / f"bayesflow-{version}").is_dir():
        pytest.skip(f"no reported models for bayesflow=={version}")
    manifest = json.loads((folder / f"manifest_bf{version.replace('.', '')}.json").read_text())
    test_data = load_split(Paths.from_yaml().original_data, "test")
    set_seed(2025)
    estimator = PosteriorEstimator.load(folder / f"bayesflow-{version}" / f"cosmo_{name}.keras")
    r = correlation(estimator.sample(test_data, num_samples=100), test_data)
    assert r == pytest.approx(manifest["models"][name]["r"], abs=0.01)
