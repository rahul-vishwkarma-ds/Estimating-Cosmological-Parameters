import pytest
import yaml
from run_hypothesis import commands, set_items

from cosmo_abi.config import PROJECT_ROOT, parse_key_values
from cosmo_abi.experiments import HypothesisPlan, Run, write_json

PLANS = sorted((PROJECT_ROOT / "experiments").glob("*/hypothesis.yaml"))


def write_plan(folder, **changes):
    plan = {"statement": "s", "bayesflow": "2.0.5", "data": "data/original", "seed": 1,
            "runs": {"r01_a": None, "r02_b": {"summary_from": "r01_a"}}, **changes}
    (folder / "hypothesis.yaml").write_text(yaml.safe_dump(plan))
    return folder


@pytest.mark.parametrize("path", PLANS, ids=lambda path: path.parent.name)
def test_plans_of_the_project_are_valid(path):
    plan = HypothesisPlan.from_folder(path.parent)
    assert plan.runs["r02_spline"].summary_from == "r01_affine"      # as in the original notebook
    if path.parent.name.startswith(("01_", "02_")):   # the runs of the original notebook: no early stopping
        assert all(run.training == {"patience": None} for run in plan.runs.values())
    else:                                             # patience from configs/training.yaml
        assert not any(run.training for run in plan.runs.values())
        assert plan.runs["r03_spline_new_cnn"].summary_from is None      # the fair comparison
    assert plan.simulate or (PROJECT_ROOT / plan.data).is_dir()


def test_plan_errors(tmp_path):
    with pytest.raises(ValueError, match="not an earlier run"):
        HypothesisPlan.from_folder(write_plan(tmp_path, runs={"r01_a": {"summary_from": "r02_b"}}))
    with pytest.raises(ValueError, match="run label"):
        HypothesisPlan.from_folder(write_plan(tmp_path, runs={"affine": {}}))
    with pytest.raises(RuntimeError, match="needs bayesflow==1.0"):
        HypothesisPlan.from_folder(write_plan(tmp_path, bayesflow="1.0")).check_bayesflow()


def test_commands_skip_finished_steps(tmp_path):
    plan = HypothesisPlan.from_folder(write_plan(tmp_path))
    assert len(commands(plan, tmp_path)) == 4                       # train + evaluate, twice
    done = Run(tmp_path / "r01_a")
    done.evaluation_dir.mkdir(parents=True)
    done.model_path.touch()
    write_json(done.dir / "run_info.json", {})
    write_json(done.evaluation_dir / "metrics.json", {})
    steps = commands(plan, tmp_path)
    assert len(steps) == 2
    assert steps[0][-2:] == ["--summary-from", str(tmp_path / "r01_a")]


def test_changes_survive_the_command_line():
    changes = {"permutation": None, "depth": 4, "summary_filters": [8, 8, 8], "coupling_transform": "affine"}
    assert parse_key_values(set_items(changes)[1::2]) == changes


def test_new_runs_are_numbered(tmp_path):
    assert [Run.create(tmp_path, "x").name for _ in range(2)] == ["r01_x", "r02_x"]


def test_plan_simulates_missing_data_and_checks_existing(tmp_path):
    plan = HypothesisPlan.from_folder(write_plan(
        tmp_path, data="data/sim/no_such_data", simulate={"seed": 3, "sizes": [8, 4, 4]}))
    assert commands(plan, tmp_path)[0][-8:] == ["--name", "no_such_data", "--seed", "3",
                                                "--sizes", "8", "4", "4"]
    sizes = {"training": 8, "validation": 4, "test": 4}
    plan.simulate.check({"seed": 3, "sizes": sizes, "changes": []})
    with pytest.raises(ValueError, match="other settings"):
        plan.simulate.check({"seed": 4, "sizes": sizes, "changes": []})
