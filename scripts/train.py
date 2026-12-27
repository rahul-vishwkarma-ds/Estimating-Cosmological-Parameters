"""
train.py
========
Trains one estimator and writes everything about it into a run folder (cosmo_abi.experiments.Run).

    python scripts/train.py --name spline                                # -> experiments/r01_spline/
    python scripts/train.py --name affine --set model.coupling_transform=affine --set epochs=50
    python scripts/train.py --name smoke --max-n 256 --set epochs=1      # quick test

Settings: configs/model.yaml and configs/training.yaml, changed with --set (model.<key>=... for the
model, <key>=... for the training). Comparisons of several runs: scripts/run_hypothesis.py.
"""

import argparse
import time
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")   # save figures only, no windows

from cosmo_abi.config import Paths, parse_key_values, split_sections
from cosmo_abi.datasets import load_info, load_split
from cosmo_abi.estimator import PosteriorEstimator, TrainingConfig, set_seed
from cosmo_abi.evaluation import save_loss_plot
from cosmo_abi.experiments import Run, git_describe, package_versions, relative_to_project, write_json
from cosmo_abi.networks import ModelConfig


def parse_args(argv=None):
    paths = Paths.from_yaml()
    p = argparse.ArgumentParser(description="Train a posterior estimator.")
    p.add_argument("--data-dir", type=Path, default=paths.original_data,
                   help="data set folder (default: the data of the report)")
    where = p.add_mutually_exclusive_group(required=True)
    where.add_argument("--name", help="new folder experiments/r<NN>_<name>/")
    where.add_argument("--run-dir", type=Path, help="use this folder (scripts/run_hypothesis.py)")
    p.add_argument("--seed", type=int, default=2025)
    p.add_argument("--summary-from", type=Path, metavar="RUN_DIR",
                   help="start from the trained summary network of this run")
    p.add_argument("--max-n", type=int, help="use only the first N spectra of each split")
    p.add_argument("--set", action="append", metavar="KEY=VALUE", dest="changes",
                   help="change one setting: epochs=50, model.depth=4; repeatable")
    return p.parse_args(argv)


def main():
    args = parse_args()
    changes = split_sections(parse_key_values(args.changes), ("model", "training"), default="training")
    model_cfg = ModelConfig.from_yaml(**changes["model"])
    train_cfg = TrainingConfig.from_yaml(**changes["training"])
    training_data = load_split(args.data_dir, "training", args.max_n)
    validation_data = load_split(args.data_dir, "validation", args.max_n)

    if args.run_dir:
        run = Run(args.run_dir)
        if run.model_path.exists():
            raise SystemExit(f"{run.dir} holds a trained model already")
        run.dir.mkdir(parents=True, exist_ok=True)
    else:
        run = Run.create(Paths.from_yaml().experiments_dir, args.name)
    print(f"run folder: {run.dir}")
    git = git_describe()   # the code this run starts with
    model_cfg.to_yaml(run.dir / "model.yaml")
    train_cfg.to_yaml(run.dir / "training.yaml")

    summary_network = None
    if args.summary_from:
        summary_network = Run(args.summary_from).load_estimator().summary_network
    set_seed(args.seed)
    estimator = PosteriorEstimator(model_cfg, train_cfg, summary_network)
    start = time.time()
    history = estimator.fit(training_data, validation_data, verbose=2)
    seconds = time.time() - start

    estimator.save(run.model_path)
    write_json(run.dir / "history.json", history)
    save_loss_plot(history, run.dir / "loss.png")
    epochs_run = len(history["val_loss"])
    best_epoch = min(range(epochs_run), key=history["val_loss"].__getitem__) + 1
    kept_epoch = epochs_run if train_cfg.patience is None else best_epoch   # the epoch of the saved weights
    write_json(run.dir / "run_info.json", {
        "created": f"{datetime.now():%Y-%m-%dT%H:%M:%S}", "seed": args.seed,
        "data_dir": relative_to_project(args.data_dir), "data_seed": load_info(args.data_dir).get("seed"),
        "n_training": len(training_data["H0"]), "n_validation": len(validation_data["H0"]),
        "summary_from": relative_to_project(args.summary_from) if args.summary_from else None,
        "final_loss": history["loss"][-1], "final_val_loss": history["val_loss"][-1],
        "epochs_run": epochs_run, "kept_epoch": kept_epoch,
        "kept_val_loss": history["val_loss"][kept_epoch - 1],
        "seconds": round(seconds, 1), "git": git, "versions": package_versions()})
    print(f"trained {epochs_run} epochs in {seconds / 60:.1f} min; weights of epoch {kept_epoch}, "
          f"val_loss {history['val_loss'][kept_epoch - 1]:.3f}")


if __name__ == "__main__":
    main()
