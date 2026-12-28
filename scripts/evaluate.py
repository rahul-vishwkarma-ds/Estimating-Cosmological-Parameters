"""
evaluate.py
===========
Posterior draws, metrics and diagnostic plots of a trained run on the test split of its data.

    python scripts/evaluate.py experiments/02_affine_vs_spline_bf205/r02_spline

Writes <run>/evaluation/: metrics.json, calibration_ecdf.png, recovery.png, z_score_contraction.png,
posterior_draws.npz (not in git), evaluation.yaml and evaluation_info.json (settings, versions).
Settings: configs/evaluation.yaml. An existing evaluation is replaced.
"""

import argparse
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")   # save figures only, no windows

import numpy as np

from cosmo_abi.config import PROJECT_ROOT, parse_key_values
from cosmo_abi.datasets import load_split
from cosmo_abi.estimator import set_seed
from cosmo_abi.evaluation import EvaluationConfig, compute_metrics, save_diagnostics
from cosmo_abi.experiments import Run, git_describe, package_versions, relative_to_project, write_json


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Evaluate a trained run on simulated test spectra.")
    p.add_argument("run", type=Path, help="run folder")
    p.add_argument("--data-dir", type=Path, help="other data set (default: the data of the run)")
    p.add_argument("--max-n", type=int, help="use only the first N test spectra")
    p.add_argument("--set", action="append", metavar="KEY=VALUE", dest="changes",
                   help="change one setting, e.g. num_samples=200; repeatable")
    return p.parse_args(argv)


def main():
    args = parse_args()
    run = Run(args.run)
    info = run.info
    cfg = EvaluationConfig.from_yaml(**parse_key_values(args.changes))
    seed = info["seed"] if cfg.seed is None else cfg.seed
    data_dir = args.data_dir or PROJECT_ROOT / info["data_dir"]
    test_data = load_split(data_dir, "test", args.max_n)
    trained, installed = info["versions"]["bayesflow"], package_versions()["bayesflow"]
    if trained != installed:
        raise SystemExit(f"{run.name} was trained with bayesflow {trained}, installed is {installed}: "
                         "the versions standardize the spectra differently")

    start = time.time()
    set_seed(seed)   # before loading: the model gets its random generator when it is loaded
    draws = run.load_estimator().sample(test_data, cfg.num_samples)
    metrics = compute_metrics(draws, test_data, seed)
    save_diagnostics(draws, test_data, run.evaluation_dir)
    cfg.to_yaml(run.evaluation_dir / "evaluation.yaml")
    np.savez_compressed(run.evaluation_dir / "posterior_draws.npz", **draws)
    write_json(run.evaluation_dir / "metrics.json", metrics)
    write_json(run.evaluation_dir / "evaluation_info.json", {
        "data_dir": relative_to_project(data_dir), "n_test": len(test_data["H0"]), "seed": seed,
        "seconds": round(time.time() - start, 1), "git": git_describe(), "versions": package_versions()})
    for name, values in metrics.items():
        print(f"{name:18s}" + "  ".join(f"{k} {v:.3f}" for k, v in values.items()))


if __name__ == "__main__":
    main()
