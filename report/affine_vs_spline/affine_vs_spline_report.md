# Coupling flow: affine vs. spline

Rahul Vishwkarma · Simulation-based inference project with Maria Levina, TU Dortmund University · 27 December 2026

PDF: [affine_vs_spline_report.pdf](affine_vs_spline_report.pdf). Made by `scripts/make_report.py`.

## Question

Does a spline coupling flow recover the cosmological parameters better than an affine coupling flow? The project report said yes, clearly. It used BayesFlow 2.0.4, which standardises sequences wrongly: it counts spectra instead of values, so the spectra reach the network √256 = 16 times too small. BayesFlow 2.0.5 fixes this. The same comparison is therefore made with both versions.

## Test-set comparison

1,000 test spectra, 1,000 posterior draws each. A = affine, S = spline; bold = better of the two. One training per setting: descriptive results, no claim of statistical significance.

**BayesFlow 2.0.4, data of the project report**

| Parameter | Correlation A | Correlation S | NRMSE A | NRMSE S | Calib. error A | Calib. error S | Contraction A | Contraction S |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Hubble constant H₀ | 0.884 | **0.981** | 0.191 | **0.085** | **0.006** | 0.009 | 0.856 | **0.964** |
| Matter density Ωₘ | 0.730 | **0.952** | 0.278 | **0.131** | **0.004** | 0.013 | 0.557 | **0.882** |
| Spectral index nₛ | 0.869 | **0.979** | 0.198 | **0.086** | **0.005** | 0.009 | 0.787 | **0.951** |
| *ideal value* | *1* | *1* | *0* | *0* | *0* | *0* | *1* | *1* |

**BayesFlow 2.0.5, data of the project report**

| Parameter | Correlation A | Correlation S | NRMSE A | NRMSE S | Calib. error A | Calib. error S | Contraction A | Contraction S |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Hubble constant H₀ | 0.981 | **0.984** | 0.081 | **0.076** | 0.018 | **0.009** | 0.975 | **0.976** |
| Matter density Ωₘ | 0.951 | **0.954** | 0.128 | **0.124** | 0.011 | **0.005** | 0.897 | **0.908** |
| Spectral index nₛ | 0.979 | **0.981** | 0.084 | **0.082** | 0.009 | **0.008** | 0.955 | 0.955 |
| *ideal value* | *1* | *1* | *0* | *0* | *0* | *0* | *1* | *1* |

## Findings

**The advantage of the spline flow came mostly from the software error.** With 2.0.4 the spline flow is far better, above all for Ωₘ. With 2.0.5 the affine flow is almost as good for every parameter.

**Calibration did not reveal the error.** The affine posteriors of 2.0.4 are calibrated, but wide (low contraction): honest about knowing little. Only the comparison of the two versions shows that the network, not the data, was the limit.

**The remaining difference is not evidence for the spline.** There is one training per setting, and the spline run continues with the summary network already trained in the affine run.

---

## Run 1 of 4: `01_coupling_bf204 / r01_affine`

| | |
|---|---|
| Spectra | linear log₁₀ P(k) from CAMB at z = 0; 256 wavenumbers, log₁₀ k from -4 to 1 (h/Mpc) |
| Noise | Gaussian on log₁₀ P(k), σ = 0.2 |
| Prior | uniform: H₀ ∈ [30, 100], Ωₘ ∈ [0.1, 0.6], nₛ ∈ [0.8, 1.5] |
| Data | 10,000 train, 1,000 val., 1,000 test |
| Folder | data/original (made without a seed) |
| BayesFlow | 2.0.4 (Keras 3.11.1, TensorFlow 2.19.1) |
| Summary net | 1D CNN, filters (32, 64, 32), 32 summaries; new |
| Inference net | affine coupling flow, depth 6, MLP 2×128, no permutation |
| Optimiser | Adam, batch 128, gradient clipping 1.5 |
| Learning rate | warm-up to 0.0005, then cosine decay to 0 |
| Epochs | 200, no early stopping |
| Training | CPU, 15 min, seed 2025 |

| Parameter | Correlation run | Correlation spline | NRMSE run | NRMSE spline | Calib. error run | Calib. error spline | Contraction run | Contraction spline |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Hubble constant H₀ | 0.884 | **0.981** | 0.191 | **0.085** | **0.006** | 0.009 | 0.856 | **0.964** |
| Matter density Ωₘ | 0.730 | **0.952** | 0.278 | **0.131** | **0.004** | 0.013 | 0.557 | **0.882** |
| Spectral index nₛ | 0.869 | **0.979** | 0.198 | **0.086** | **0.005** | 0.009 | 0.787 | **0.951** |
| *ideal value* | *1* | *1* | *0* | *0* | *0* | *0* | *1* | *1* |

**What happened.** The validation loss ended at -2.20 (training -2.18); its best value was -2.20 at epoch 193 of 200. Training and validation loss stay close: no overfitting. After epoch 50 the validation loss jumped up by more than 2 in 1 epoch. Compared with the spline flow of the same BayesFlow version, the NRMSE is higher for all three parameters.

![Loss](../../experiments/01_coupling_bf204/r01_affine/loss.png)

**Loss:** negative log-likelihood per epoch, training and validation.

![Recovery](../../experiments/01_coupling_bf204/r01_affine/evaluation/recovery.png)

**Recovery:** posterior median and interval vs. true value; r = correlation.

![Calibration](../../experiments/01_coupling_bf204/r01_affine/evaluation/calibration_ecdf.png)

**Calibration:** rank ECDF minus uniform; a curve inside the grey 95 % band means calibrated posteriors.

![Contraction vs. z-score](../../experiments/01_coupling_bf204/r01_affine/evaluation/z_score_contraction.png)

**Contraction vs. z-score:** good posteriors are narrow (contraction near 1) and unbiased (|z| < 2).

---

## Run 2 of 4: `01_coupling_bf204 / r02_spline`

| | |
|---|---|
| Spectra | linear log₁₀ P(k) from CAMB at z = 0; 256 wavenumbers, log₁₀ k from -4 to 1 (h/Mpc) |
| Noise | Gaussian on log₁₀ P(k), σ = 0.2 |
| Prior | uniform: H₀ ∈ [30, 100], Ωₘ ∈ [0.1, 0.6], nₛ ∈ [0.8, 1.5] |
| Data | 10,000 train, 1,000 val., 1,000 test |
| Folder | data/original (made without a seed) |
| BayesFlow | 2.0.4 (Keras 3.11.1, TensorFlow 2.19.1) |
| Summary net | 1D CNN, filters (32, 64, 32), 32 summaries; continued from the affine run |
| Inference net | spline coupling flow, depth 6, MLP 2×128, random permutation |
| Optimiser | Adam, batch 128, gradient clipping 1.5 |
| Learning rate | warm-up to 0.0005, then cosine decay to 0 |
| Epochs | 200, no early stopping |
| Training | CPU, 23 min, seed 2025 |

| Parameter | Correlation run | Correlation affine | NRMSE run | NRMSE affine | Calib. error run | Calib. error affine | Contraction run | Contraction affine |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Hubble constant H₀ | **0.981** | 0.884 | **0.085** | 0.191 | 0.009 | **0.006** | **0.964** | 0.856 |
| Matter density Ωₘ | **0.952** | 0.730 | **0.131** | 0.278 | 0.013 | **0.004** | **0.882** | 0.557 |
| Spectral index nₛ | **0.979** | 0.869 | **0.086** | 0.198 | 0.009 | **0.005** | **0.951** | 0.787 |
| *ideal value* | *1* | *1* | *0* | *0* | *0* | *0* | *1* | *1* |

**What happened.** The validation loss ended at -2.94 (training -2.97); its best value was -2.95 at epoch 196 of 200. Training and validation loss stay close: no overfitting. After epoch 50 the validation loss jumped up by more than 2 in 14 epochs. Compared with the affine flow of the same BayesFlow version, the NRMSE is lower for all three parameters.

![Loss](../../experiments/01_coupling_bf204/r02_spline/loss.png)

**Loss:** negative log-likelihood per epoch, training and validation.

![Recovery](../../experiments/01_coupling_bf204/r02_spline/evaluation/recovery.png)

**Recovery:** posterior median and interval vs. true value; r = correlation.

![Calibration](../../experiments/01_coupling_bf204/r02_spline/evaluation/calibration_ecdf.png)

**Calibration:** rank ECDF minus uniform; a curve inside the grey 95 % band means calibrated posteriors.

![Contraction vs. z-score](../../experiments/01_coupling_bf204/r02_spline/evaluation/z_score_contraction.png)

**Contraction vs. z-score:** good posteriors are narrow (contraction near 1) and unbiased (|z| < 2).

---

## Run 3 of 4: `02_coupling_bf205 / r01_affine`

| | |
|---|---|
| Spectra | linear log₁₀ P(k) from CAMB at z = 0; 256 wavenumbers, log₁₀ k from -4 to 1 (h/Mpc) |
| Noise | Gaussian on log₁₀ P(k), σ = 0.2 |
| Prior | uniform: H₀ ∈ [30, 100], Ωₘ ∈ [0.1, 0.6], nₛ ∈ [0.8, 1.5] |
| Data | 10,000 train, 1,000 val., 1,000 test |
| Folder | data/original (made without a seed) |
| BayesFlow | 2.0.5 (Keras 3.11.1, TensorFlow 2.19.1) |
| Summary net | 1D CNN, filters (32, 64, 32), 32 summaries; new |
| Inference net | affine coupling flow, depth 6, MLP 2×128, no permutation |
| Optimiser | Adam, batch 128, gradient clipping 1.5 |
| Learning rate | warm-up to 0.0005, then cosine decay to 0 |
| Epochs | 200, no early stopping |
| Training | CPU, 15 min, seed 2025 |

| Parameter | Correlation run | Correlation spline | NRMSE run | NRMSE spline | Calib. error run | Calib. error spline | Contraction run | Contraction spline |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Hubble constant H₀ | 0.981 | **0.984** | 0.081 | **0.076** | 0.018 | **0.009** | 0.975 | **0.976** |
| Matter density Ωₘ | 0.951 | **0.954** | 0.128 | **0.124** | 0.011 | **0.005** | 0.897 | **0.908** |
| Spectral index nₛ | 0.979 | **0.981** | 0.084 | **0.082** | 0.009 | **0.008** | 0.955 | 0.955 |
| *ideal value* | *1* | *1* | *0* | *0* | *0* | *0* | *1* | *1* |

**What happened.** The validation loss ended at -2.91 (training -2.93); its best value was -2.91 at epoch 191 of 200. Training and validation loss stay close: no overfitting. After epoch 50 the validation loss jumped up by more than 2 in 1 epoch. Compared with the spline flow of the same BayesFlow version, the NRMSE is higher for all three parameters.

![Loss](../../experiments/02_coupling_bf205/r01_affine/loss.png)

**Loss:** negative log-likelihood per epoch, training and validation.

![Recovery](../../experiments/02_coupling_bf205/r01_affine/evaluation/recovery.png)

**Recovery:** posterior median and interval vs. true value; r = correlation.

![Calibration](../../experiments/02_coupling_bf205/r01_affine/evaluation/calibration_ecdf.png)

**Calibration:** rank ECDF minus uniform; a curve inside the grey 95 % band means calibrated posteriors.

![Contraction vs. z-score](../../experiments/02_coupling_bf205/r01_affine/evaluation/z_score_contraction.png)

**Contraction vs. z-score:** good posteriors are narrow (contraction near 1) and unbiased (|z| < 2).

---

## Run 4 of 4: `02_coupling_bf205 / r02_spline`

| | |
|---|---|
| Spectra | linear log₁₀ P(k) from CAMB at z = 0; 256 wavenumbers, log₁₀ k from -4 to 1 (h/Mpc) |
| Noise | Gaussian on log₁₀ P(k), σ = 0.2 |
| Prior | uniform: H₀ ∈ [30, 100], Ωₘ ∈ [0.1, 0.6], nₛ ∈ [0.8, 1.5] |
| Data | 10,000 train, 1,000 val., 1,000 test |
| Folder | data/original (made without a seed) |
| BayesFlow | 2.0.5 (Keras 3.11.1, TensorFlow 2.19.1) |
| Summary net | 1D CNN, filters (32, 64, 32), 32 summaries; continued from the affine run |
| Inference net | spline coupling flow, depth 6, MLP 2×128, random permutation |
| Optimiser | Adam, batch 128, gradient clipping 1.5 |
| Learning rate | warm-up to 0.0005, then cosine decay to 0 |
| Epochs | 200, no early stopping |
| Training | CPU, 23 min, seed 2025 |

| Parameter | Correlation run | Correlation affine | NRMSE run | NRMSE affine | Calib. error run | Calib. error affine | Contraction run | Contraction affine |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Hubble constant H₀ | **0.984** | 0.981 | **0.076** | 0.081 | **0.009** | 0.018 | **0.976** | 0.975 |
| Matter density Ωₘ | **0.954** | 0.951 | **0.124** | 0.128 | **0.005** | 0.011 | **0.908** | 0.897 |
| Spectral index nₛ | **0.981** | 0.979 | **0.082** | 0.084 | **0.008** | 0.009 | 0.955 | 0.955 |
| *ideal value* | *1* | *1* | *0* | *0* | *0* | *0* | *1* | *1* |

**What happened.** The validation loss ended at -3.00 (training -3.01); its best value was -3.00 at epoch 194 of 200. Training and validation loss stay close: no overfitting. After epoch 50 the validation loss jumped up by more than 2 in 8 epochs. Compared with the affine flow of the same BayesFlow version, the NRMSE is lower for all three parameters.

![Loss](../../experiments/02_coupling_bf205/r02_spline/loss.png)

**Loss:** negative log-likelihood per epoch, training and validation.

![Recovery](../../experiments/02_coupling_bf205/r02_spline/evaluation/recovery.png)

**Recovery:** posterior median and interval vs. true value; r = correlation.

![Calibration](../../experiments/02_coupling_bf205/r02_spline/evaluation/calibration_ecdf.png)

**Calibration:** rank ECDF minus uniform; a curve inside the grey 95 % band means calibrated posteriors.

![Contraction vs. z-score](../../experiments/02_coupling_bf205/r02_spline/evaluation/z_score_contraction.png)

**Contraction vs. z-score:** good posteriors are narrow (contraction near 1) and unbiased (|z| < 2).
