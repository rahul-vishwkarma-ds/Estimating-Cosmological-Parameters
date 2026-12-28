# Coupling flow: affine vs. spline

Rahul Vishwkarma · Simulation-based inference project with Maria Levina, TU Dortmund University · 28 December 2026

PDF: [affine_vs_spline_report.pdf](affine_vs_spline_report.pdf). Made by `scripts/make_report.py`.

## Question

Does a spline coupling flow recover the cosmological parameters better than an affine coupling flow? The project report said yes, clearly. But it used BayesFlow 2.0.4, which standardises sequences wrongly (the spectra reach the network √256 = 16 times too small; fixed in 2.0.5), and its spline flow continued with the CNN already trained with the affine flow. Here each flow is trained together with its own new CNN, with both versions, on the data of the report.

## Test-set comparison

1,000 test spectra, 1,000 posterior draws each. A = affine, S = spline; bold = best. One training per setting: descriptive results, no claim of statistical significance.

**BayesFlow 2.0.4, data of the project report**

| Parameter | Correlation A | Correlation S | NRMSE A | NRMSE S | Calib. error A | Calib. error S | Contraction A | Contraction S |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Hubble constant H₀ | 0.881 | 0.881 | 0.196 | 0.196 | **0.014** | 0.020 | 0.842 | **0.850** |
| Matter density Ωₘ | 0.727 | **0.751** | 0.281 | **0.271** | **0.012** | 0.018 | 0.551 | **0.575** |
| Spectral index nₛ | 0.872 | **0.874** | 0.196 | **0.195** | 0.007 | **0.005** | **0.794** | 0.792 |
| *ideal value* | *1* | *1* | *0* | *0* | *0* | *0* | *1* | *1* |

**BayesFlow 2.0.5, data of the project report**

| Parameter | Correlation A | Correlation S | NRMSE A | NRMSE S | Calib. error A | Calib. error S | Contraction A | Contraction S |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Hubble constant H₀ | 0.982 | 0.982 | **0.078** | 0.083 | 0.019 | **0.013** | **0.977** | 0.973 |
| Matter density Ωₘ | 0.953 | 0.953 | **0.124** | 0.127 | 0.012 | **0.006** | **0.901** | 0.898 |
| Spectral index nₛ | 0.980 | 0.980 | **0.080** | 0.085 | 0.008 | **0.006** | **0.959** | 0.948 |
| *ideal value* | *1* | *1* | *0* | *0* | *0* | *0* | *1* | *1* |

## Findings

**The spline flow is not better by itself.** With 2.0.5, both flows reach the same correlations, 0.98 for H₀ and nₛ and 0.95 for Ωₘ.

**With 2.0.4, both flows end with a poor model.** The correlation for Ωₘ is only 0.73 (affine) and 0.75 (spline). The network, not the data, is the limit.

**Calibration did not reveal the poor models.** Their rank ECDFs stay inside the 95 % bands, but their posteriors are wide (low contraction). With 2.0.5, the spline flow is not well calibrated for nₛ: its curve leaves the band. The other curves only touch the edge.

**Note on earlier runs, no longer in the project (git commit b6c2f02).** They explain the result of the project report: with 2.0.4, a spline flow that continued with the CNN of the affine run reached 0.984, 0.954 and 0.982 (H₀, Ωₘ, nₛ). On newly simulated data, the affine flow also ended well with 2.0.4 (0.976, 0.951, 0.979), the spline flow with a new CNN did not: with 2.0.4, training a new CNN is unreliable, not always bad. Patience 50 stopped two of the earlier runs too early.

---

## Run 1 of 4: `01_affine_vs_spline_bf204 / r01_affine`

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
| Epochs | at most 200, patience 50, best weights kept |
| Training | CPU, 15 min, seed 2025 |

| Parameter | Correlation A | Correlation S | NRMSE A | NRMSE S | Calib. error A | Calib. error S | Contraction A | Contraction S |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Hubble constant H₀ | 0.881 | 0.881 | 0.196 | 0.196 | **0.014** | 0.020 | 0.842 | **0.850** |
| Matter density Ωₘ | 0.727 | **0.751** | 0.281 | **0.271** | **0.012** | 0.018 | 0.551 | **0.575** |
| Spectral index nₛ | 0.872 | **0.874** | 0.196 | **0.195** | 0.007 | **0.005** | **0.794** | 0.792 |
| *ideal value* | *1* | *1* | *0* | *0* | *0* | *0* | *1* | *1* |

A = this run (affine); S = r02_spline (spline).

**What happened.** The best validation loss was -2.20, at epoch 193. All 200 epochs were used; the weights are those of epoch 193. Training and validation loss stay close there: no overfitting. Compared with the run r02_spline, the NRMSE is higher for all three parameters.

![Loss](../../experiments/01_affine_vs_spline_bf204/r01_affine/loss.png)

**Loss:** negative log-likelihood per epoch, training and validation.

![Recovery](../../experiments/01_affine_vs_spline_bf204/r01_affine/evaluation/recovery.png)

**Recovery:** posterior median and interval vs. true value; r = correlation.

![Calibration](../../experiments/01_affine_vs_spline_bf204/r01_affine/evaluation/calibration_ecdf.png)

**Calibration:** rank ECDF minus uniform; a curve inside the grey 95 % band means calibrated posteriors.

![Contraction vs. z-score](../../experiments/01_affine_vs_spline_bf204/r01_affine/evaluation/z_score_contraction.png)

**Contraction vs. z-score:** good posteriors are narrow (contraction near 1) and unbiased (|z| < 2).

---

## Run 2 of 4: `01_affine_vs_spline_bf204 / r02_spline`

| | |
|---|---|
| Spectra | linear log₁₀ P(k) from CAMB at z = 0; 256 wavenumbers, log₁₀ k from -4 to 1 (h/Mpc) |
| Noise | Gaussian on log₁₀ P(k), σ = 0.2 |
| Prior | uniform: H₀ ∈ [30, 100], Ωₘ ∈ [0.1, 0.6], nₛ ∈ [0.8, 1.5] |
| Data | 10,000 train, 1,000 val., 1,000 test |
| Folder | data/original (made without a seed) |
| BayesFlow | 2.0.4 (Keras 3.11.1, TensorFlow 2.19.1) |
| Summary net | 1D CNN, filters (32, 64, 32), 32 summaries; new |
| Inference net | spline coupling flow, depth 6, MLP 2×128, random permutation |
| Optimiser | Adam, batch 128, gradient clipping 1.5 |
| Learning rate | warm-up to 0.0005, then cosine decay to 0 |
| Epochs | at most 200, patience 50, best weights kept |
| Training | CPU, 26 min, seed 2025 |

| Parameter | Correlation S | Correlation A | NRMSE S | NRMSE A | Calib. error S | Calib. error A | Contraction S | Contraction A |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Hubble constant H₀ | 0.881 | 0.881 | 0.196 | 0.196 | 0.020 | **0.014** | **0.850** | 0.842 |
| Matter density Ωₘ | **0.751** | 0.727 | **0.271** | 0.281 | 0.018 | **0.012** | **0.575** | 0.551 |
| Spectral index nₛ | **0.874** | 0.872 | **0.195** | 0.196 | **0.005** | 0.007 | 0.792 | **0.794** |
| *ideal value* | *1* | *1* | *0* | *0* | *0* | *0* | *1* | *1* |

S = this run (spline); A = r01_affine (affine).

**What happened.** The best validation loss was -2.27, at epoch 193. All 200 epochs were used; the weights are those of epoch 193. Training and validation loss stay close there: no overfitting. After epoch 50 the validation loss was more than 2 above the best in 6 epochs. Compared with the run r01_affine, the NRMSE is lower for all three parameters.

![Loss](../../experiments/01_affine_vs_spline_bf204/r02_spline/loss.png)

**Loss:** negative log-likelihood per epoch, training and validation.

![Recovery](../../experiments/01_affine_vs_spline_bf204/r02_spline/evaluation/recovery.png)

**Recovery:** posterior median and interval vs. true value; r = correlation.

![Calibration](../../experiments/01_affine_vs_spline_bf204/r02_spline/evaluation/calibration_ecdf.png)

**Calibration:** rank ECDF minus uniform; a curve inside the grey 95 % band means calibrated posteriors.

![Contraction vs. z-score](../../experiments/01_affine_vs_spline_bf204/r02_spline/evaluation/z_score_contraction.png)

**Contraction vs. z-score:** good posteriors are narrow (contraction near 1) and unbiased (|z| < 2).

---

## Run 3 of 4: `02_affine_vs_spline_bf205 / r01_affine`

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
| Epochs | at most 200, patience 50, best weights kept |
| Training | CPU, 15 min, seed 2025 |

| Parameter | Correlation A | Correlation S | NRMSE A | NRMSE S | Calib. error A | Calib. error S | Contraction A | Contraction S |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Hubble constant H₀ | 0.982 | 0.982 | **0.078** | 0.083 | 0.019 | **0.013** | **0.977** | 0.973 |
| Matter density Ωₘ | 0.953 | 0.953 | **0.124** | 0.127 | 0.012 | **0.006** | **0.901** | 0.898 |
| Spectral index nₛ | 0.980 | 0.980 | **0.080** | 0.085 | 0.008 | **0.006** | **0.959** | 0.948 |
| *ideal value* | *1* | *1* | *0* | *0* | *0* | *0* | *1* | *1* |

A = this run (affine); S = r02_spline (spline).

**What happened.** The best validation loss was -2.98, at epoch 190. All 200 epochs were used; the weights are those of epoch 190. Training and validation loss stay close there: no overfitting. Compared with the run r02_spline, the NRMSE is lower for all three parameters.

![Loss](../../experiments/02_affine_vs_spline_bf205/r01_affine/loss.png)

**Loss:** negative log-likelihood per epoch, training and validation.

![Recovery](../../experiments/02_affine_vs_spline_bf205/r01_affine/evaluation/recovery.png)

**Recovery:** posterior median and interval vs. true value; r = correlation.

![Calibration](../../experiments/02_affine_vs_spline_bf205/r01_affine/evaluation/calibration_ecdf.png)

**Calibration:** rank ECDF minus uniform; a curve inside the grey 95 % band means calibrated posteriors.

![Contraction vs. z-score](../../experiments/02_affine_vs_spline_bf205/r01_affine/evaluation/z_score_contraction.png)

**Contraction vs. z-score:** good posteriors are narrow (contraction near 1) and unbiased (|z| < 2).

---

## Run 4 of 4: `02_affine_vs_spline_bf205 / r02_spline`

| | |
|---|---|
| Spectra | linear log₁₀ P(k) from CAMB at z = 0; 256 wavenumbers, log₁₀ k from -4 to 1 (h/Mpc) |
| Noise | Gaussian on log₁₀ P(k), σ = 0.2 |
| Prior | uniform: H₀ ∈ [30, 100], Ωₘ ∈ [0.1, 0.6], nₛ ∈ [0.8, 1.5] |
| Data | 10,000 train, 1,000 val., 1,000 test |
| Folder | data/original (made without a seed) |
| BayesFlow | 2.0.5 (Keras 3.11.1, TensorFlow 2.19.1) |
| Summary net | 1D CNN, filters (32, 64, 32), 32 summaries; new |
| Inference net | spline coupling flow, depth 6, MLP 2×128, random permutation |
| Optimiser | Adam, batch 128, gradient clipping 1.5 |
| Learning rate | warm-up to 0.0005, then cosine decay to 0 |
| Epochs | at most 200, patience 50, best weights kept |
| Training | CPU, 26 min, seed 2025 |

| Parameter | Correlation S | Correlation A | NRMSE S | NRMSE A | Calib. error S | Calib. error A | Contraction S | Contraction A |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Hubble constant H₀ | 0.982 | 0.982 | 0.083 | **0.078** | **0.013** | 0.019 | 0.973 | **0.977** |
| Matter density Ωₘ | 0.953 | 0.953 | 0.127 | **0.124** | **0.006** | 0.012 | 0.898 | **0.901** |
| Spectral index nₛ | 0.980 | 0.980 | 0.085 | **0.080** | **0.006** | 0.008 | 0.948 | **0.959** |
| *ideal value* | *1* | *1* | *0* | *0* | *0* | *0* | *1* | *1* |

S = this run (spline); A = r01_affine (affine).

**What happened.** The best validation loss was -3.00, at epoch 197. All 200 epochs were used; the weights are those of epoch 197. Training and validation loss stay close there: no overfitting. Compared with the run r01_affine, the NRMSE is higher for all three parameters.

![Loss](../../experiments/02_affine_vs_spline_bf205/r02_spline/loss.png)

**Loss:** negative log-likelihood per epoch, training and validation.

![Recovery](../../experiments/02_affine_vs_spline_bf205/r02_spline/evaluation/recovery.png)

**Recovery:** posterior median and interval vs. true value; r = correlation.

![Calibration](../../experiments/02_affine_vs_spline_bf205/r02_spline/evaluation/calibration_ecdf.png)

**Calibration:** rank ECDF minus uniform; a curve inside the grey 95 % band means calibrated posteriors.

![Contraction vs. z-score](../../experiments/02_affine_vs_spline_bf205/r02_spline/evaluation/z_score_contraction.png)

**Contraction vs. z-score:** good posteriors are narrow (contraction near 1) and unbiased (|z| < 2).
