# Estimating Cosmological Parameters with Amortized Bayesian Inference

Simulation-based inference project, TU Dortmund University, summer term 2025.
Maria Levina and Rahul Vishwkarma.

A neural network learns the posterior of three cosmological parameters from a noisy matter power
spectrum: the Hubble constant H₀, the matter density Ωₘ and the spectral index nₛ. It is trained on
spectra simulated with CAMB (neural posterior estimation with BayesFlow). After training, the posterior
for a new spectrum takes a fraction of a second.

![Recovery of the parameters](experiments/02_affine_vs_spline_bf205/r02_spline/evaluation/recovery.png)

## Results

Correlation of posterior mean and true value on 1000 simulated test spectra. Each flow is trained together
with its own new CNN:

| BayesFlow | Coupling flow | H₀ | Ωₘ | nₛ |
|---|---|---|---|---|
| 2.0.4 | affine | 0.881 | 0.727 | 0.872 |
|  | spline | 0.881 | 0.751 | 0.874 |
| 2.0.5 | affine | 0.982 | 0.953 | 0.980 |
|  | spline | 0.982 | 0.953 | 0.980 |

- **The parameters are recovered well** with BayesFlow 2.0.5: the correlation is 0.95 for Ωₘ and 0.98 for H₀
  and nₛ.
- **The spline flow is not better by itself.** With 2.0.5, both flows reach the same correlations.
- **With BayesFlow 2.0.4 both flows end with a poor model.** This version standardizes sequences wrongly, so
  the spectra reach the network √256 = 16 times too small.
- **Calibration does not show the poor models**: their rank ECDFs stay inside the 95 % bands, their posteriors
  are only wide. With 2.0.5, the curve of the spline flow for nₛ leaves its band.

There is one training per setting, so small differences mean nothing.

**Why the [report](report/SBI_Project.pdf) found a large advantage of the spline flow** (0.985 / 0.956 / 0.982
against 0.894 / 0.766 / 0.882): it used 2.0.4, and its spline flow did not start with a new CNN but continued
with the one trained with the affine flow. The models trained like this are in
[`archive/reported_models/`](archive/reported_models/README.md). More runs, also on newly simulated data, were
removed from the project; they are in git commit `b6c2f02`. There, one of two affine trainings with 2.0.4 ended
well: with this version, training a new CNN is unreliable, not always bad.

Full comparison, one page per run:
[report on the affine and the spline flow](report/affine_vs_spline/affine_vs_spline_report.pdf)
([Markdown](report/affine_vs_spline/affine_vs_spline_report.md)); as a notebook:
[`notebooks/02_results.ipynb`](notebooks/02_results.ipynb).

## Method

| Step | Choice | Settings |
|---|---|---|
| Prior | H₀ ~ U(30, 100), Ωₘ ~ U(0.1, 0.6), nₛ ~ U(0.8, 1.5) | `configs/prior.yaml` |
| Simulator | log₁₀ P(k) from CAMB at 256 wavenumbers, plus Gaussian noise with standard deviation 0.2 | `configs/simulator.yaml` |
| Networks | 1D CNN (spectrum → 32 numbers), then a coupling flow with 6 layers | `configs/model.yaml` |
| Training | 10 000 spectra, at most 200 epochs of 79 batches of 128, Adam, early stopping (patience 50) | `configs/training.yaml` |
| Evaluation | 1000 posterior draws for each of 1000 test spectra | `configs/evaluation.yaml` |

## Setup

Python 3.11, with the exact package versions of the results:

```bash
python3.11 -m venv .venv
.venv/bin/python -m pip install -e ".[dev]" -c requirements-lock.txt
source .venv/bin/activate
```

The results depend on the BayesFlow version. For `experiments/01_affine_vs_spline_bf204`,
make a second environment and run `python -m pip install bayesflow==2.0.4` in it afterwards. The scripts
stop if the version does not fit.

## Use a trained model

```python
from cosmo_abi.config import Paths
from cosmo_abi.datasets import load_split
from cosmo_abi.experiments import Run

test_data = load_split(Paths.from_yaml().original_data, "test", max_n=5)
estimator = Run("experiments/02_affine_vs_spline_bf205/r02_spline").load_estimator()
draws = estimator.sample(test_data, num_samples=1000)   # {"H0": (5, 1000, 1), "Omega_m": ..., "n_s": ...}
```

## Reproduce

```bash
# metrics and plots of a trained model (1-2 minutes)
python scripts/evaluate.py experiments/02_affine_vs_spline_bf205/r02_spline

# train and evaluate both flows again, into a new folder (about 35 minutes on a laptop CPU)
python scripts/run_hypothesis.py experiments/02_affine_vs_spline_bf205 --out repeat

# one training with other settings
python scripts/train.py --name shallow --set model.depth=3 --set epochs=50

# new data (hours at the full size; small sizes for a test)
python scripts/simulate.py --name tiny --sizes 8 4 4 --seed 1
```

A plan with a `simulate` section can also run on Kaggle, with newly simulated data (needs the `kaggle` command
with a login; everything there is private). A test of a few minutes:

```bash
python scripts/kaggle_submit.py run jobs/kaggle/smoke_test
python scripts/kaggle_submit.py status jobs/kaggle/smoke_test
```

What repeats exactly, and what does not:

- **Simulation**: the same seed gives the same data, whatever the number of workers. The data of the report
  was made without a seed, so it is kept in [`data/original/`](data/original/README.md).
- **Training**: with the same seed, the package gives the same losses as the original notebook
  (`tests/regression/test_training.py`). Another computer rounds differently, so a repeated training
  agrees closely but not digit for digit: repeating a training from Kaggle on a laptop changed the
  correlations by at most 0.002.
- **Records**: every run folder holds its settings, seed, losses, git commit and package versions.

## Repository

```
src/cosmo_abi/    the package
  config.py         YamlConfig: YAML files <-> read-only config objects; Paths
  prior.py          ParameterPrior
  simulator.py      PowerSpectrumSimulator: parameters -> noisy spectrum
  datasets.py       load and save training, validation and test data
  networks.py       CNNSummaryNet, coupling flow
  estimator.py      PosteriorEstimator: fit, sample, save, load
  evaluation.py     metrics; loss and diagnostic plots of BayesFlow
  experiments.py    HypothesisPlan, Run
  plotting.py       plots of prior and spectra
configs/          default settings, one file per section
scripts/          simulate.py, train.py, evaluate.py, run_hypothesis.py (all three), kaggle_submit.py,
                  make_report.py
experiments/      one folder per plan (hypothesis.yaml), one run folder per model
notebooks/        01 simulator, 02 results
tests/            unit tests; regression tests against the original notebook
data/original/    the data of the report
report/           the project report and its figures; affine_vs_spline/: the comparison with all runs
jobs/kaggle/      runner and smoke test for Kaggle
archive/          the original notebooks; reported_models/: the models of the report, trained again
```

A variant is a change on the command line or in a plan, not a new file: `--set KEY=VALUE`.

## Tests

```bash
python -m pytest        # 37 tests, about 4 minutes; 2 are skipped, they need the other BayesFlow version
ruff check
```
