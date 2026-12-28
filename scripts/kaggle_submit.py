"""
kaggle_submit.py
================
Runs a plan on Kaggle instead of on this computer: simulation, training and evaluation, on CPUs (no GPU
quota). Everything on Kaggle is private. Needs the kaggle command with a login (~/.kaggle/access_token).

    python scripts/kaggle_submit.py run jobs/kaggle/smoke_test    # first: a quick test
    python scripts/kaggle_submit.py simulate experiments/<plan>   # data, on 4 machines
    python scripts/kaggle_submit.py run experiments/<plan>        # training and evaluation
    python scripts/kaggle_submit.py status experiments/<plan>
    python scripts/kaggle_submit.py fetch experiments/<plan>      # results -> plan folder
    python scripts/kaggle_submit.py fetch-data experiments/<plan> # data -> data/sim/

The plan needs a `simulate` section (see the smoke test): existing data is not sent to Kaggle.
`simulate` and `run` first send the committed code as the dataset cosmo-abi-code; the runs record the commit.
`run` uses the data notebooks of `simulate` if they exist (they must be complete) and simulates the data
itself otherwise. Plans with the same data share the data notebooks.
"""

import argparse
import json
import re
import shutil
import subprocess
import sys
import tempfile
import time
import zipfile
from pathlib import Path

from run_hypothesis import simulate_command

from cosmo_abi.config import PROJECT_ROOT
from cosmo_abi.experiments import COMMIT_FILE, HypothesisPlan

PARTS = 4
CODE_DATASET = "cosmo-abi-code"
CODE_PATHS = ("src", "scripts", "configs", "pyproject.toml", "requirements-lock.txt")
RUNNER = PROJECT_ROOT / "jobs" / "kaggle" / "runner.py"


def kaggle(*args, check=True):
    result = subprocess.run(["kaggle", *args], capture_output=True, text=True)
    if check and result.returncode:
        raise SystemExit(f"kaggle {' '.join(args[:2])} failed:\n{result.stdout}{result.stderr}")
    return result.stdout


def username():
    return re.search(r"username: (\S+)", kaggle("config", "view"))[1]


def slug(name):
    """03_new_data_bf205 -> cosmo-abi-03-new-data-bf205 (the form of Kaggle names)"""
    return "cosmo-abi-" + re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")


def data_slugs(plan):
    """The notebooks that simulate the parts of the plan's data."""
    return [slug(f"data-{Path(plan.data).name}-{number}-of-{PARTS}") for number in range(1, PARTS + 1)]


def state(ref):
    """complete, running, queued, error, ...; None if the notebook does not exist."""
    answer = kaggle("kernels", "status", ref, check=False)
    found = re.search(r'status "(?:KernelWorkerStatus\.)?(\w+)"', answer)
    return found[1].lower() if found else None


def upload_code(user, plan):
    """The committed code and the plan -> new version of the private dataset cosmo-abi-code."""
    def git(*args):
        return subprocess.run(["git", *args], cwd=PROJECT_ROOT, capture_output=True, text=True,
                              check=True).stdout.strip()

    plan_file = (plan.folder / "hypothesis.yaml").relative_to(PROJECT_ROOT).as_posix()
    changed = git("status", "--porcelain", "--", *CODE_PATHS, plan_file)
    if changed:
        raise SystemExit(f"commit first; uncommitted changes:\n{changed}")
    commit, ref = git("rev-parse", "--short", "HEAD"), f"{user}/{CODE_DATASET}"
    with tempfile.TemporaryDirectory() as tmp:
        plans = git("ls-files", "*/hypothesis.yaml").splitlines()   # all plans: jobs may run side by side
        git("archive", "--format=zip", f"--add-virtual-file={COMMIT_FILE}:{commit}\n",
            "-o", f"{tmp}/{CODE_DATASET}.zip", "HEAD", *CODE_PATHS, *plans)
        (Path(tmp) / "dataset-metadata.json").write_text(json.dumps(
            {"title": CODE_DATASET, "id": ref, "licenses": [{"name": "other"}]}))
        exists = "ready" in kaggle("datasets", "status", ref, check=False)
        kaggle("datasets", *(("version", "-m", commit) if exists else ("create",)), "-p", tmp)
    for _ in range(60):   # Kaggle processes the upload first
        time.sleep(5)
        if "ready" in kaggle("datasets", "status", ref, check=False):
            print(f"code: commit {commit}")
            return
    raise SystemExit(f"{ref} is not ready after 5 minutes")


def push(user, name, plan, commands, outputs, inputs=()):
    """Start one private CPU notebook that runs `commands`."""
    source = RUNNER.read_text()
    for setting, value in {"BAYESFLOW": plan.bayesflow, "COMMANDS": commands, "OUTPUTS": outputs}.items():
        source = re.sub(rf"^{setting} = .*$", lambda _, line=f"{setting} = {value!r}": line, source,
                        count=1, flags=re.M)
    with tempfile.TemporaryDirectory() as tmp:
        (Path(tmp) / RUNNER.name).write_text(source)
        (Path(tmp) / "kernel-metadata.json").write_text(json.dumps({
            "id": f"{user}/{name}", "title": name, "code_file": RUNNER.name, "language": "python",
            "kernel_type": "script", "is_private": True, "enable_gpu": False, "enable_internet": True,
            "dataset_sources": [f"{user}/{CODE_DATASET}"],
            "kernel_sources": [f"{user}/{source_name}" for source_name in inputs]}))
        answer = kaggle("kernels", "push", "-p", tmp)
    if "successfully pushed" not in answer:   # the kaggle command reports this error with exit code 0
        raise SystemExit(f"{name} did not start:\n{answer}")
    print(f"started https://www.kaggle.com/code/{user}/{name}", flush=True)


def portable(command):
    """A command of this computer -> the same command in the project folder on Kaggle."""
    paths = [part.replace(f"{PROJECT_ROOT}/", "") for part in command]
    return ["python" if part == sys.executable else part for part in paths]


def simulate(user, plan):
    if not plan.simulate:
        raise SystemExit(f"{plan.folder.name} has no simulate section")
    upload_code(user, plan)
    command = [*portable(simulate_command(plan)), "--workers", "4"]
    for number, name in enumerate(data_slugs(plan), start=1):
        push(user, name, plan, [[*command, "--part", f"{number}/{PARTS}"]], {plan.data: "files"})


def run(user, plan):
    if not plan.simulate:
        raise SystemExit(f"{plan.folder.name} uses existing data, which is not sent to Kaggle")
    parts = data_slugs(plan)
    states = [state(f"{user}/{name}") for name in parts]
    commands = []
    if any(states):
        if set(states) != {"complete"}:
            raise SystemExit(f"the data notebooks are not complete: {dict(zip(parts, states, strict=True))}")
        commands.append([*portable(simulate_command(plan)), "--merge", str(PARTS)])
    else:
        parts = []
    folder = plan.folder.relative_to(PROJECT_ROOT).as_posix()
    commands.append(["python", "scripts/run_hypothesis.py", folder])
    upload_code(user, plan)
    push(user, slug(plan.folder.name), plan, commands, {folder: "zip"}, inputs=parts)


def status(user, plan):
    for name in [*(data_slugs(plan) if plan.simulate else ()), slug(plan.folder.name)]:
        print(f"{name:55s} {state(f'{user}/{name}') or 'not started'}")


def fetch(user, plan):
    """Results -> the plan folder. Existing run folders are not overwritten."""
    with tempfile.TemporaryDirectory() as tmp:
        kaggle("kernels", "output", f"{user}/{slug(plan.folder.name)}", "-p", tmp)
        zipfile.ZipFile(Path(tmp) / f"{plan.folder.name}.zip").extractall(tmp)
        for run_dir in sorted((Path(tmp) / plan.folder.name).glob("r[0-9][0-9]_*")):
            target = plan.folder / run_dir.name
            if target.exists():
                raise SystemExit(f"{target} exists already")
            shutil.copytree(run_dir, target)
            print(f"fetched {target}")
        for log in Path(tmp).glob("*.log"):
            shutil.copy2(log, plan.folder / "kaggle.log")


def fetch_data(user, plan):
    """The part files -> data/sim/<name>/, merged there."""
    data_dir = PROJECT_ROOT / plan.data
    data_dir.mkdir(parents=True, exist_ok=True)
    for name in data_slugs(plan):
        with tempfile.TemporaryDirectory() as tmp:
            kaggle("kernels", "output", f"{user}/{name}", "-p", tmp)
            for part in Path(tmp).rglob("*_part_*_of_*.npz"):
                shutil.copy2(part, data_dir)
    subprocess.run([*simulate_command(plan), "--merge", str(PARTS)], check=True)
    for part in data_dir.glob("*_part_*_of_*.npz"):
        part.unlink()


COMMANDS = {"simulate": simulate, "run": run, "status": status, "fetch": fetch, "fetch-data": fetch_data}


def main():
    p = argparse.ArgumentParser(description="Run a plan on Kaggle.")
    p.add_argument("command", choices=COMMANDS)
    p.add_argument("folder", type=Path, help="folder with hypothesis.yaml")
    args = p.parse_args()
    COMMANDS[args.command](username(), HypothesisPlan.from_folder(args.folder.resolve()))


if __name__ == "__main__":
    main()
