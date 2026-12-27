"""Shared by all tests: the scripts folder is importable, no plot windows, no GPU."""

import os
import sys

import pytest

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
os.environ.setdefault("MPLBACKEND", "Agg")

from cosmo_abi.config import PROJECT_ROOT  # noqa: E402

sys.path.insert(0, str(PROJECT_ROOT / "scripts"))


@pytest.fixture(scope="module")
def eager():
    """Run TensorFlow step by step: compiling the graphs of very short trainings would take minutes."""
    import tensorflow as tf

    tf.config.run_functions_eagerly(True)
    yield
    tf.config.run_functions_eagerly(False)
