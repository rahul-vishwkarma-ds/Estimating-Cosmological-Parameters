"""
runner.py
=========
The Kaggle side of scripts/kaggle_submit.py, which fills in the three settings and pushes this file as a
private notebook. It installs Python 3.11 with the versions of requirements-lock.txt, runs the commands
in a copy of the project and leaves their results in the output of the notebook.
"""

import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

BAYESFLOW = None   # version to install
COMMANDS = []      # commands to run in the project; "python" is the Python of the new environment
OUTPUTS = {}       # {folder in the project: "files" (copied) or "zip" (as <folder name>.zip)}

INPUT, WORKING = Path("/kaggle/input"), Path("/kaggle/working")
PROJECT, ENV = Path("/tmp/project"), Path("/tmp/env")


def run(*command, **kwargs):
    print("$", *command, flush=True)
    subprocess.run([str(part) for part in command], check=True, **kwargs)


def copy_code():
    """The code dataset -> PROJECT. Kaggle shows a zip file as it is or already unpacked."""
    archives = list(INPUT.rglob("cosmo-abi-code.zip"))
    if archives and archives[0].is_file():
        zipfile.ZipFile(archives[0]).extractall(PROJECT)
    else:
        shutil.copytree(next(INPUT.rglob("pyproject.toml")).parent, PROJECT)
    print("code:", (PROJECT / "COMMIT").read_text().strip(), flush=True)


def install():
    run(sys.executable, "-m", "pip", "install", "-q", "uv")
    uv = (sys.executable, "-m", "uv")
    run(*uv, "venv", "-q", "--python", "3.11", ENV)
    lock = (PROJECT / "requirements-lock.txt").read_text().splitlines()
    versions = [f"bayesflow=={BAYESFLOW}" if line.startswith("bayesflow==") else line for line in lock]
    (PROJECT / "requirements-kaggle.txt").write_text("\n".join(versions))
    pip = (*uv, "pip", "install", "-q", "--python", ENV / "bin" / "python")
    run(*pip, "-r", PROJECT / "requirements-kaggle.txt")
    run(*pip, "--no-deps", "-e", PROJECT)


def copy_parts():
    """Simulated part files (output of other notebooks) -> data/sim/<name>/."""
    for part in sorted(INPUT.rglob("*_part_*_of_*.npz")):
        folder = PROJECT / "data" / "sim" / part.name.split("_part_")[0]
        folder.mkdir(parents=True, exist_ok=True)
        shutil.copy2(part, folder)
        print("part:", part, flush=True)


def save_outputs():
    for name, how in OUTPUTS.items():
        folder = PROJECT / name
        if not folder.exists():
            print("no output", name)
        elif how == "zip":
            shutil.make_archive(str(WORKING / folder.name), "zip", folder.parent, folder.name)
        else:
            shutil.copytree(folder, WORKING, dirs_exist_ok=True)


copy_code()
install()
copy_parts()
try:
    for command in COMMANDS:
        run(*[ENV / "bin" / "python" if part == "python" else part for part in command], cwd=PROJECT)
finally:   # also after an error: finished runs are not lost
    save_outputs()
