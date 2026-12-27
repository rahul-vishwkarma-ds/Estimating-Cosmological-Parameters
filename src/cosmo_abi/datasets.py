"""
datasets.py
===========
A data set is a folder with three files (splits): training, validation and test data.

    data = load_split("data/original", "training")
    # {"H0": (10000, 1), "Omega_m": ..., "n_s": ..., "log_P_k_noisy": (10000, 256, 1)}

data/original holds the .pkl files of the project report, scripts/simulate.py writes .npz files.
"""

import json
import pickle
from pathlib import Path

import numpy as np

SPLITS = ("training", "validation", "test")
INFO_FILE = "simulation_info.json"


def load_split(data_dir, split, max_n=None):
    """The arrays of one split; max_n: only the first max_n spectra (for quick tests)."""
    if split not in SPLITS:
        raise ValueError(f"split must be one of {SPLITS}, got {split!r}")
    npz, pkl = (Path(data_dir) / f"{split}_data{ending}" for ending in (".npz", ".pkl"))
    if npz.exists():
        with np.load(npz) as file:
            data = dict(file)
    elif pkl.exists():   # only open .pkl files you trust: loading one can run code
        with open(pkl, "rb") as file:
            data = pickle.load(file)
    else:
        raise FileNotFoundError(f"no {npz.name} or {pkl.name} in {data_dir}")
    return {name: values[:max_n] for name, values in data.items()}


def save_splits(data, sizes, out_dir):
    """Cut `data` into consecutive splits of the given sizes, {"training": 10000, ...}, and save them."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    start = 0
    for split, size in sizes.items():
        np.savez(out_dir / f"{split}_data.npz", **{k: v[start:start + size] for k, v in data.items()})
        start += size


def load_info(data_dir):
    """How the data was simulated (simulation_info.json), {} if not recorded."""
    path = Path(data_dir) / INFO_FILE
    return json.loads(path.read_text()) if path.exists() else {}
