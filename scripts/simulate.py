"""
simulate.py
===========
Simulates a data set with PowerSpectrumSimulator in parallel and saves it to data/sim/<name>/:
training_data.npz, validation_data.npz, test_data.npz and simulation_info.json (seed and all
settings, so the data set can be made again).

    python scripts/simulate.py --name report_size --seed 1      # 10 000 / 1000 / 1000 as in the report
    python scripts/simulate.py --name tiny --sizes 8 4 4 --seed 1               # quick test
    python scripts/simulate.py --name low_noise --seed 1 --set noise_sigma=0.1 --set prior.H0.low=50

The same seed gives the same data set, whatever the number of workers.
CAMB needs several CPU seconds per spectrum: the full size takes hours on a laptop. It can be split over
several computers; the merged data set is identical to the one simulated in one go:

    python scripts/simulate.py --name report_size --seed 1 --part 1/4     # on computer 1, and so on
    python scripts/simulate.py --name report_size --seed 1 --merge 4      # with all part files in one folder
"""

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")   # one thread per worker; must be set before importing camb

import argparse
import json
import multiprocessing
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from tqdm import tqdm

from cosmo_abi.config import Paths, parse_key_values
from cosmo_abi.datasets import INFO_FILE, SPLITS, save_splits
from cosmo_abi.experiments import git_describe, package_versions, write_json
from cosmo_abi.prior import load_prior, prior_record
from cosmo_abi.simulator import PowerSpectrumSimulator, SimulatorConfig

SPECTRA_PER_TASK = 4   # part of the random stream: changing it changes the data of a seed

_simulator = None   # one simulator per worker process


def _init_worker(simulator_changes, prior_changes):
    global _simulator
    _simulator = PowerSpectrumSimulator.from_yaml(simulator_changes=simulator_changes,
                                                  prior_changes=prior_changes)


def _simulate_task(task):
    """One batch. Each task has its own seed, so its result does not depend on the worker."""
    seed, size = task
    _simulator.reseed(seed)
    return _simulator.sample(size)


def parse_changes(items):
    """["noise_sigma=0.1", "prior.H0.low=50"] -> ({"noise_sigma": 0.1}, {"H0": {"low": 50}})"""
    simulator, prior = {}, {}
    for key, value in parse_key_values(items).items():
        if key.startswith("prior."):
            _, name, bound = key.split(".")
            prior.setdefault(name, {})[bound] = value
        else:
            simulator[key] = value
    return simulator, prior


def simulate(n, seed, workers, simulator_changes=None, prior_changes=None, part=(1, 1)):
    """n spectra with their parameters, as one dict of arrays. part=(2, 4): the second quarter only."""
    sizes = [min(SPECTRA_PER_TASK, n - start) for start in range(0, n, SPECTRA_PER_TASK)]
    tasks = list(zip(np.random.SeedSequence(seed).spawn(len(sizes)), sizes, strict=True))
    number, count = part
    tasks = tasks[len(tasks) * (number - 1) // count:len(tasks) * number // count]
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn"),
                             initializer=_init_worker,
                             initargs=(simulator_changes, prior_changes)) as pool:
        batches = list(tqdm(pool.map(_simulate_task, tasks), total=len(tasks), unit="task"))
    return {name: np.concatenate([batch[name] for batch in batches]) for name in batches[0]}


def parse_part(text):
    """"2/4" -> (2, 4)"""
    number, count = (int(value) for value in text.split("/"))
    if not 1 <= number <= count:
        raise argparse.ArgumentTypeError(f"part must be between 1/{count} and {count}/{count}, got {text}")
    return number, count


def part_file(name, part):
    """The part files of a data set carry its name, so files of different data sets cannot be mixed up."""
    return f"{name}_part_{part[0]}_of_{part[1]}.npz"


def merge_parts(out_dir, name, count, settings):
    """The part files in out_dir as one dict of arrays; stops if a part has other settings."""
    parts = []
    for number in range(1, count + 1):
        with np.load(out_dir / part_file(name, (number, count))) as file:
            part = dict(file)
        if json.loads(str(part.pop("settings"))) != settings:
            raise SystemExit(f"{part_file(name, (number, count))} was simulated with other settings")
        parts.append(part)
    return {key: np.concatenate([part[key] for part in parts]) for key in parts[0]}


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Simulate noisy matter power spectra.")
    p.add_argument("--name", required=True, help="folder in data/sim/")
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--sizes", type=int, nargs=3, default=[10_000, 1000, 1000],
                   metavar=("TRAINING", "VALIDATION", "TEST"))
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--set", action="append", metavar="KEY=VALUE", dest="changes",
                   help="change a simulator setting (noise_sigma=0.1) or prior.<parameter>.<low|high>")
    split = p.add_mutually_exclusive_group()
    split.add_argument("--part", type=parse_part, metavar="I/N", help="simulate only part I of N")
    split.add_argument("--merge", type=int, metavar="N", help="join the N part files to the data set")
    return p.parse_args(argv)


def main():
    args = parse_args()
    out_dir = Paths.from_yaml().sim_dir / args.name
    if (out_dir / INFO_FILE).exists():
        raise SystemExit(f"{out_dir} exists already; choose another --name")
    simulator_changes, prior_changes = parse_changes(args.changes)
    sizes = dict(zip(SPLITS, args.sizes, strict=True))
    settings = {   # wrong settings stop here, not in a worker
        "seed": args.seed, "sizes": sizes, "changes": args.changes or [],
        "simulator": SimulatorConfig.from_yaml(**simulator_changes).to_dict(),
        "prior": prior_record(load_prior(changes=prior_changes))}

    start = time.time()
    if args.merge:
        data = merge_parts(out_dir, args.name, args.merge, settings)
    else:
        data = simulate(sum(args.sizes), args.seed, args.workers, simulator_changes, prior_changes,
                        args.part or (1, 1))
    if args.part:
        out_dir.mkdir(parents=True, exist_ok=True)
        np.savez(out_dir / part_file(args.name, args.part), settings=json.dumps(settings), **data)
    else:
        save_splits(data, sizes, out_dir)
        write_json(out_dir / INFO_FILE, {
            **settings, "parts": args.merge or 1, "seconds": round(time.time() - start, 1),
            "git": git_describe(), "versions": package_versions()})
    print(f"saved to {out_dir} in {(time.time() - start) / 60:.1f} min")


if __name__ == "__main__":
    main()
