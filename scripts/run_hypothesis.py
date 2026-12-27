"""
run_hypothesis.py
=================
Simulates the data of a plan (experiments/<plan>/hypothesis.yaml) if the plan says how and the data does
not exist yet, then trains and evaluates every run. Finished steps are skipped, so a stopped plan
continues where it was. On Kaggle instead of here: scripts/kaggle_submit.py.

    python scripts/run_hypothesis.py experiments/02_coupling_bf205 --dry-run          # show the commands
    python scripts/run_hypothesis.py experiments/02_coupling_bf205 --out /tmp/repeat  # train again elsewhere

Each step runs in its own process, so a run does not depend on what ran before it.
"""

import argparse
import shlex
import subprocess
import sys
from pathlib import Path

import yaml

from cosmo_abi.config import PROJECT_ROOT, Paths
from cosmo_abi.datasets import load_info
from cosmo_abi.experiments import HypothesisPlan, Run

SCRIPTS = Path(__file__).resolve().parent


def set_items(changes, prefix=""):
    """{"depth": 4} -> ["--set", "model.depth=4"] with prefix "model."."""
    items = []
    for key, value in changes.items():
        text = yaml.safe_dump(value, default_flow_style=True).removesuffix("...\n").strip()
        items += ["--set", f"{prefix}{key}={text}"]
    return items


def simulate_command(plan):
    """The command that makes the data of the plan."""
    data_dir = PROJECT_ROOT / plan.data
    if data_dir.parent != Paths.from_yaml().sim_dir:
        raise ValueError(f"simulated data belongs into {Paths.from_yaml().sim_dir}, not {data_dir}")
    items = [item for change in plan.simulate.changes for item in ("--set", change)]
    return [sys.executable, str(SCRIPTS / "simulate.py"), "--name", data_dir.name,
            "--seed", str(plan.simulate.seed), "--sizes", *map(str, plan.simulate.sizes), *items]


def commands(plan, out_dir):
    """The commands still to run, in order."""
    steps = []
    if plan.simulate:
        info = load_info(PROJECT_ROOT / plan.data)
        if info:
            plan.simulate.check(info)
        else:
            steps.append(simulate_command(plan))
    for label, run_plan in plan.runs.items():
        run = Run(out_dir / label)
        if not run.is_trained:
            train = [sys.executable, str(SCRIPTS / "train.py"), "--run-dir", str(run.dir),
                     "--data-dir", str(PROJECT_ROOT / plan.data), "--seed", str(plan.seed),
                     *set_items(run_plan.model, "model."), *set_items(run_plan.training)]
            if run_plan.summary_from:
                train += ["--summary-from", str(out_dir / run_plan.summary_from)]
            steps.append(train)
        if not run.is_evaluated:
            steps.append([sys.executable, str(SCRIPTS / "evaluate.py"), str(run.dir)])
    return steps


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Train and evaluate the runs of a plan.")
    p.add_argument("folder", type=Path, help="experiments/<plan>")
    p.add_argument("--out", type=Path, help="write the run folders here instead of into the plan folder")
    p.add_argument("--dry-run", action="store_true", help="only print the commands")
    return p.parse_args(argv)


def main():
    args = parse_args()
    plan = HypothesisPlan.from_folder(args.folder)
    if not args.dry_run:
        plan.check_bayesflow()
    steps = commands(plan, (args.out or plan.folder).resolve())
    if not steps:
        print("nothing to do: every run is trained and evaluated")
    for step in steps:
        print("$", shlex.join(step), flush=True)
        if not args.dry_run:
            subprocess.run(step, check=True)


if __name__ == "__main__":
    main()
