# Reported models

The models of the project report, trained again with its notebook. The files of the original training were not
kept, so the numbers agree closely with the report but not exactly.

Retrained on 2026-12-27 from the cells of `Final.ipynb`, unchanged, on Kaggle (CPU, Python 3.11,
Keras 3.11.1, TensorFlow 2.19.1, seed 2025). `cosmo_spline.keras` is the final model.
The report used BayesFlow 2.0.4; the same training with 2.0.5 is here for comparison.

| Folder | Correlation H0 / Omega_m / n_s: spline | affine |
|---|---|---|
| `bayesflow-2.0.4/` (matches the report) | 0.981 / 0.952 / 0.979 | 0.884 / 0.730 / 0.869 |
| `bayesflow-2.0.5/` | 0.984 / 0.954 / 0.981 | 0.981 / 0.951 / 0.979 |
| report | 0.985 / 0.956 / 0.982 | 0.894 / 0.766 / 0.882 |

The two folders differ only in the BayesFlow version. 2.0.4 counts samples wrongly when it
standardizes a sequence, so the input spectra reach the network about 16 times too small. 2.0.5 fixes
this, and the affine flow is then about as good as the spline flow. The spline run also starts from the
summary network already trained in the affine run.

BayesFlow 2.0.6 and later turn dropout on in the flow during training; do not use them to rerun the
notebook. On 2.0.6 the estimates were biased and poorly calibrated.

## Files

Per folder, for `affine` and `spline`:

| File | Content |
|---|---|
| `cosmo_*.keras`, `cosmo_*.weights.h5` | the trained model; only its weights |
| `posterior_*.npz` | 1000 posterior draws for each of the 1000 test spectra (`samples`: H0, Omega_m, n_s), true values, spectra, losses |
| `losses_*`, `recovery_*`, `calibration_ecdf_*`, `z_score_contraction_*` | the diagnostic plots of BayesFlow |

`tests/regression/test_training.py` checks that the models give the correlations of the manifests.

## Loading

Use the BayesFlow version of the folder you load from:

    pip install bayesflow==2.0.4 keras==3.11.1 tensorflow==2.19.1

    from load_model import load_model
    model = load_model("bayesflow-2.0.4/cosmo_spline.keras")
    samples = model.sample(num_samples=1000, conditions={"log_P_k_noisy": spectra})  # spectra: (n, 256, 1)
