"""
experiments.py
==============
A plan compares settings, a run folder keeps everything about one trained model.

    plan = HypothesisPlan.from_folder("experiments/02_affine_vs_spline_bf205")   # hypothesis.yaml
    plan.runs["r01_affine"].model        # {"coupling_transform": "affine", "permutation": None}

    run = Run("experiments/02_affine_vs_spline_bf205/r01_affine")
    run.history, run.info, run.metrics                                  # the recorded files
    run.load_estimator()                                                # the trained model
"""

import json
import platform
import re
import subprocess
from dataclasses import dataclass, field
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import yaml

from cosmo_abi.config import PROJECT_ROOT

PACKAGES = ("bayesflow", "keras", "tensorflow", "numpy", "camb")
COMMIT_FILE = "COMMIT"
RUN_LABEL = re.compile(r"r\d\d_\w+")


@dataclass(frozen=True)
class RunPlan:
    """The changes of one run to configs/model.yaml and configs/training.yaml."""

    model: dict = field(default_factory=dict)
    training: dict = field(default_factory=dict)
    summary_from: str | None = None   # start from the trained summary network of this run


@dataclass(frozen=True)
class SimulationPlan:
    """How scripts/simulate.py makes the data of a plan."""

    seed: int
    sizes: tuple[int, int, int]   # training, validation, test
    changes: tuple[str, ...] = ()   # KEY=VALUE, as for --set

    def check(self, info):
        """Stop if existing data (its simulation_info.json) was simulated differently."""
        found = (info.get("seed"), tuple(info.get("sizes", {}).values()), tuple(info.get("changes", ())))
        if found != (self.seed, self.sizes, self.changes):
            raise ValueError(f"the data was simulated with other settings: {found}, the plan has {self}")


@dataclass(frozen=True)
class HypothesisPlan:
    """experiments/<plan>/hypothesis.yaml: what is compared, on which data, with which BayesFlow."""

    folder: Path
    statement: str
    bayesflow: str   # exact version; the results depend on it
    data: str        # folder of the data set, relative to the project root
    seed: int
    runs: dict[str, RunPlan]
    simulate: SimulationPlan | None = None   # None: the data exists already

    def __post_init__(self):
        done = []
        for label, run in self.runs.items():
            if not RUN_LABEL.fullmatch(label):
                raise ValueError(f"run label must look like r01_affine, got {label!r}")
            if run.summary_from is not None and run.summary_from not in done:
                raise ValueError(f"{label}: summary_from {run.summary_from!r} is not an earlier run")
            done.append(label)

    @classmethod
    def from_folder(cls, folder):
        """Read <folder>/hypothesis.yaml. Unknown or missing keys raise a TypeError."""
        folder = Path(folder)
        raw = yaml.safe_load((folder / "hypothesis.yaml").read_text())
        runs = {label: RunPlan(**(changes or {})) for label, changes in raw.pop("runs").items()}
        if raw.get("simulate"):
            values = {k: tuple(v) if isinstance(v, list) else v for k, v in raw["simulate"].items()}
            raw["simulate"] = SimulationPlan(**values)
        return cls(folder=folder, runs=runs, **raw)

    def check_bayesflow(self):
        """Stop if another BayesFlow version is installed than the plan needs."""
        installed = version("bayesflow")
        if installed != self.bayesflow:
            raise RuntimeError(f"{self.folder.name} needs bayesflow=={self.bayesflow}, but {installed} "
                               "is installed (see Setup in README.md)")


class Run:
    """One run folder:

    model.keras                              the trained estimator
    model.yaml, training.yaml                the settings used
    history.json, loss.png                   training and validation loss per epoch
    run_info.json                            data, seed, time, git commit, package versions
    evaluation/                              written by scripts/evaluate.py
    """

    def __init__(self, folder):
        self.dir = Path(folder)
        self.name = self.dir.name

    def __repr__(self):
        return f"Run({str(self.dir)!r})"

    @classmethod
    def create(cls, base, name):
        """New folder base/r<NN>_<name>/ with the next free number."""
        base = Path(base)
        numbers = [int(d.name[1:3]) for d in base.glob("r[0-9][0-9]_*") if d.is_dir()]
        run = cls(base / f"r{max(numbers, default=0) + 1:02d}_{name}")
        run.dir.mkdir(parents=True)
        return run

    @property
    def model_path(self):
        return self.dir / "model.keras"

    @property
    def evaluation_dir(self):
        return self.dir / "evaluation"

    @property
    def is_trained(self):
        return self.model_path.exists() and (self.dir / "run_info.json").exists()

    @property
    def is_evaluated(self):
        return (self.evaluation_dir / "metrics.json").exists()

    @property
    def info(self):
        return read_json(self.dir / "run_info.json")

    @property
    def history(self):
        return read_json(self.dir / "history.json")

    @property
    def metrics(self):
        return read_json(self.evaluation_dir / "metrics.json")

    def load_estimator(self):
        # imported here: importing BayesFlow takes seconds
        from cosmo_abi.estimator import PosteriorEstimator

        return PosteriorEstimator.load(self.model_path)


def read_json(path):
    return json.loads(Path(path).read_text())


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2) + "\n")


def relative_to_project(path):
    """Paths in the records are relative to the project, so they mean the same on every computer."""
    path = Path(path).resolve()
    return str(path.relative_to(PROJECT_ROOT) if path.is_relative_to(PROJECT_ROOT) else path)


def git_describe():
    """Commit of the code, with '-dirty' if src/, scripts/ or configs/ have uncommitted changes;
    without git (code sent to Kaggle by scripts/kaggle_submit.py): the commit in the COMMIT file."""
    def git(*args):
        return subprocess.run(["git", *args], cwd=PROJECT_ROOT, capture_output=True, text=True,
                              check=True).stdout.strip()

    try:
        changed = git("status", "--porcelain", "--", "src", "scripts", "configs")
        return git("rev-parse", "--short", "HEAD") + ("-dirty" if changed else "")
    except (OSError, subprocess.CalledProcessError):
        commit_file = PROJECT_ROOT / COMMIT_FILE
        return commit_file.read_text().strip() if commit_file.exists() else "unknown"


def package_versions():
    """Python and key package versions, for the records."""
    versions = {"python": platform.python_version()}
    for name in PACKAGES:
        try:
            versions[name] = version(name)
        except PackageNotFoundError:
            versions[name] = None
    return versions
