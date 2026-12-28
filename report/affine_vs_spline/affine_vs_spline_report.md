# Coupling flow: affine vs. spline

Rahul Vishwkarma · Simulation-based inference project with Maria Levina, TU Dortmund University · 28 December 2026

PDF: [affine_vs_spline_report.pdf](affine_vs_spline_report.pdf). Made by `scripts/make_report.py`.

## Question

Does a spline coupling flow recover the cosmological parameters better than an affine coupling flow? The project report said yes, clearly. But it used BayesFlow 2.0.4, which standardises sequences wrongly (the spectra reach the network √256 = 16 times too small; fixed in 2.0.5), and its spline flow continued with the CNN already trained with the affine flow. Here the spline flow is also trained with its own new CNN, with both versions, on the data of the report and on newly simulated data.

## Test-set comparison

1,000 test spectra, 1,000 posterior draws each. A = affine, S+ = spline, CNN of A, S = spline, new CNN; bold = best. One training per setting: descriptive results, no claim of statistical significance.

**BayesFlow 2.0.4, data of the project report**

| Parameter | Correlation A | Correlation S+ | Correlation S | NRMSE A | NRMSE S+ | NRMSE S | Calib. error A | Calib. error S+ | Calib. error S | Contraction A | Contraction S+ | Contraction S |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Hubble constant H₀ | 0.881 | **0.984** | 0.881 | 0.196 | **0.074** | 0.196 | 0.014 | **0.009** | 0.020 | 0.842 | **0.978** | 0.850 |
| Matter density Ωₘ | 0.727 | **0.954** | 0.751 | 0.281 | **0.126** | 0.271 | 0.012 | **0.005** | 0.018 | 0.551 | **0.911** | 0.575 |
| Spectral index nₛ | 0.872 | **0.982** | 0.874 | 0.196 | **0.079** | 0.195 | 0.007 | **0.003** | 0.005 | 0.794 | **0.960** | 0.792 |
| *ideal value* | *1* | *1* | *1* | *0* | *0* | *0* | *0* | *0* | *0* | *1* | *1* | *1* |

**BayesFlow 2.0.5, data of the project report**

| Parameter | Correlation A | Correlation S+ | Correlation S | NRMSE A | NRMSE S+ | NRMSE S | Calib. error A | Calib. error S+ | Calib. error S | Contraction A | Contraction S+ | Contraction S |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Hubble constant H₀ | 0.982 | 0.965 | 0.982 | **0.078** | 0.131 | 0.083 | 0.019 | 0.058 | **0.013** | **0.977** | 0.935 | 0.973 |
| Matter density Ωₘ | 0.953 | 0.912 | 0.953 | **0.124** | 0.191 | 0.127 | 0.012 | 0.057 | **0.006** | **0.901** | 0.728 | 0.898 |
| Spectral index nₛ | 0.980 | 0.958 | 0.980 | **0.080** | 0.132 | 0.085 | 0.008 | 0.022 | **0.006** | **0.959** | 0.882 | 0.948 |
| *ideal value* | *1* | *1* | *1* | *0* | *0* | *0* | *0* | *0* | *0* | *1* | *1* | *1* |

**BayesFlow 2.0.4, newly simulated data**

| Parameter | Correlation A | Correlation S+ | Correlation S | NRMSE A | NRMSE S+ | NRMSE S | Calib. error A | Calib. error S+ | Calib. error S | Contraction A | Contraction S+ | Contraction S |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Hubble constant H₀ | 0.976 | **0.982** | 0.853 | 0.091 | **0.079** | 0.211 | 0.008 | **0.004** | 0.013 | 0.972 | **0.973** | 0.813 |
| Matter density Ωₘ | 0.951 | 0.951 | 0.728 | 0.130 | **0.128** | 0.280 | **0.007** | 0.009 | 0.017 | 0.915 | **0.917** | 0.609 |
| Spectral index nₛ | 0.979 | **0.982** | 0.873 | 0.087 | **0.081** | 0.200 | **0.007** | 0.010 | 0.019 | 0.955 | **0.960** | 0.806 |
| *ideal value* | *1* | *1* | *1* | *0* | *0* | *0* | *0* | *0* | *0* | *1* | *1* | *1* |

**BayesFlow 2.0.5, newly simulated data**

| Parameter | Correlation A | Correlation S+ | Correlation S | NRMSE A | NRMSE S+ | NRMSE S | Calib. error A | Calib. error S+ | Calib. error S | Contraction A | Contraction S+ | Contraction S |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Hubble constant H₀ | 0.978 | 0.973 | **0.979** | 0.086 | 0.101 | **0.085** | 0.018 | 0.010 | **0.009** | **0.970** | 0.966 | 0.963 |
| Matter density Ωₘ | **0.951** | 0.946 | 0.949 | **0.130** | 0.154 | 0.131 | 0.010 | 0.011 | **0.008** | 0.902 | 0.844 | **0.907** |
| Spectral index nₛ | 0.979 | 0.977 | **0.981** | 0.086 | 0.110 | **0.082** | 0.006 | 0.006 | **0.005** | 0.959 | 0.923 | **0.961** |
| *ideal value* | *1* | *1* | *1* | *0* | *0* | *0* | *0* | *0* | *0* | *1* | *1* | *1* |

## Findings

**The spline flow is not better by itself.** With 2.0.5, affine (A) and spline with a new CNN (S) are almost equal on both data sets.

**With 2.0.4, training a new CNN is unreliable, for both flows.** Three of four such trainings ended with a poor model (correlation for Ωₘ 0.73 to 0.75): both flows on the data of the report, only the spline flow on the new data. With 2.0.5 all four ended well. The spline flow that continued with a trained CNN (S+) ended well both times: this explains the result of the project report.

**Early stopping with patience 50 stopped two trainings too early.** Both are S+ with 2.0.5: the weights are from epoch 43 (NaN losses from epoch 79 on) and epoch 58, and the posteriors are not calibrated. This is no evidence against S+: trained for all 200 epochs on the data of the report, it was calibrated, with correlations of 0.984, 0.954 and 0.981.

**Calibration did not reveal the poor models.** Their calibration errors are at most 0.020, as for the good ones, but their posteriors are wide (low contraction).

---

## Run 1 of 12: `05_patience_bf204 / r01_affine`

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

A = this run (affine); S = r03_spline_new_cnn (spline, new CNN).

**What happened.** The best validation loss was -2.20, at epoch 193. All 200 epochs were used; the weights are those of epoch 193. Training and validation loss stay close there: no overfitting. Compared with the run r03_spline_new_cnn, the NRMSE is higher for all three parameters.

![Loss](../../experiments/05_patience_bf204/r01_affine/loss.png)

**Loss:** negative log-likelihood per epoch, training and validation.

![Recovery](../../experiments/05_patience_bf204/r01_affine/evaluation/recovery.png)

**Recovery:** posterior median and interval vs. true value; r = correlation.

![Calibration](../../experiments/05_patience_bf204/r01_affine/evaluation/calibration_ecdf.png)

**Calibration:** rank ECDF minus uniform; a curve inside the grey 95 % band means calibrated posteriors.

![Contraction vs. z-score](../../experiments/05_patience_bf204/r01_affine/evaluation/z_score_contraction.png)

**Contraction vs. z-score:** good posteriors are narrow (contraction near 1) and unbiased (|z| < 2).

---

## Run 2 of 12: `05_patience_bf204 / r02_spline`

| | |
|---|---|
| Spectra | linear log₁₀ P(k) from CAMB at z = 0; 256 wavenumbers, log₁₀ k from -4 to 1 (h/Mpc) |
| Noise | Gaussian on log₁₀ P(k), σ = 0.2 |
| Prior | uniform: H₀ ∈ [30, 100], Ωₘ ∈ [0.1, 0.6], nₛ ∈ [0.8, 1.5] |
| Data | 10,000 train, 1,000 val., 1,000 test |
| Folder | data/original (made without a seed) |
| BayesFlow | 2.0.4 (Keras 3.11.1, TensorFlow 2.19.1) |
| Summary net | 1D CNN, filters (32, 64, 32), 32 summaries; already trained in r01_affine |
| Inference net | spline coupling flow, depth 6, MLP 2×128, random permutation |
| Optimiser | Adam, batch 128, gradient clipping 1.5 |
| Learning rate | warm-up to 0.0005, then cosine decay to 0 |
| Epochs | at most 200, patience 50, best weights kept |
| Training | CPU, 26 min, seed 2025 |

| Parameter | Correlation S+ | Correlation A | NRMSE S+ | NRMSE A | Calib. error S+ | Calib. error A | Contraction S+ | Contraction A |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Hubble constant H₀ | **0.984** | 0.881 | **0.074** | 0.196 | **0.009** | 0.014 | **0.978** | 0.842 |
| Matter density Ωₘ | **0.954** | 0.727 | **0.126** | 0.281 | **0.005** | 0.012 | **0.911** | 0.551 |
| Spectral index nₛ | **0.982** | 0.872 | **0.079** | 0.196 | **0.003** | 0.007 | **0.960** | 0.794 |
| *ideal value* | *1* | *1* | *0* | *0* | *0* | *0* | *1* | *1* |

S+ = this run (spline, CNN of A); A = r01_affine (affine).

**What happened.** The best validation loss was -3.07, at epoch 193. All 200 epochs were used; the weights are those of epoch 193. Training and validation loss stay close there: no overfitting. After epoch 50 the validation loss was more than 2 above the best in 4 epochs. Compared with the run r01_affine, the NRMSE is lower for all three parameters.

![Loss](../../experiments/05_patience_bf204/r02_spline/loss.png)

**Loss:** negative log-likelihood per epoch, training and validation.

![Recovery](../../experiments/05_patience_bf204/r02_spline/evaluation/recovery.png)

**Recovery:** posterior median and interval vs. true value; r = correlation.

![Calibration](../../experiments/05_patience_bf204/r02_spline/evaluation/calibration_ecdf.png)

**Calibration:** rank ECDF minus uniform; a curve inside the grey 95 % band means calibrated posteriors.

![Contraction vs. z-score](../../experiments/05_patience_bf204/r02_spline/evaluation/z_score_contraction.png)

**Contraction vs. z-score:** good posteriors are narrow (contraction near 1) and unbiased (|z| < 2).

---

## Run 3 of 12: `05_patience_bf204 / r03_spline_new_cnn`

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

S = this run (spline, new CNN); A = r01_affine (affine).

**What happened.** The best validation loss was -2.27, at epoch 193. All 200 epochs were used; the weights are those of epoch 193. Training and validation loss stay close there: no overfitting. After epoch 50 the validation loss was more than 2 above the best in 6 epochs. Compared with the run r01_affine, the NRMSE is lower for all three parameters.

![Loss](../../experiments/05_patience_bf204/r03_spline_new_cnn/loss.png)

**Loss:** negative log-likelihood per epoch, training and validation.

![Recovery](../../experiments/05_patience_bf204/r03_spline_new_cnn/evaluation/recovery.png)

**Recovery:** posterior median and interval vs. true value; r = correlation.

![Calibration](../../experiments/05_patience_bf204/r03_spline_new_cnn/evaluation/calibration_ecdf.png)

**Calibration:** rank ECDF minus uniform; a curve inside the grey 95 % band means calibrated posteriors.

![Contraction vs. z-score](../../experiments/05_patience_bf204/r03_spline_new_cnn/evaluation/z_score_contraction.png)

**Contraction vs. z-score:** good posteriors are narrow (contraction near 1) and unbiased (|z| < 2).

---

## Run 4 of 12: `06_patience_bf205 / r01_affine`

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

A = this run (affine); S = r03_spline_new_cnn (spline, new CNN).

**What happened.** The best validation loss was -2.98, at epoch 190. All 200 epochs were used; the weights are those of epoch 190. Training and validation loss stay close there: no overfitting. Compared with the run r03_spline_new_cnn, the NRMSE is lower for all three parameters.

![Loss](../../experiments/06_patience_bf205/r01_affine/loss.png)

**Loss:** negative log-likelihood per epoch, training and validation.

![Recovery](../../experiments/06_patience_bf205/r01_affine/evaluation/recovery.png)

**Recovery:** posterior median and interval vs. true value; r = correlation.

![Calibration](../../experiments/06_patience_bf205/r01_affine/evaluation/calibration_ecdf.png)

**Calibration:** rank ECDF minus uniform; a curve inside the grey 95 % band means calibrated posteriors.

![Contraction vs. z-score](../../experiments/06_patience_bf205/r01_affine/evaluation/z_score_contraction.png)

**Contraction vs. z-score:** good posteriors are narrow (contraction near 1) and unbiased (|z| < 2).

---

## Run 5 of 12: `06_patience_bf205 / r02_spline`

| | |
|---|---|
| Spectra | linear log₁₀ P(k) from CAMB at z = 0; 256 wavenumbers, log₁₀ k from -4 to 1 (h/Mpc) |
| Noise | Gaussian on log₁₀ P(k), σ = 0.2 |
| Prior | uniform: H₀ ∈ [30, 100], Ωₘ ∈ [0.1, 0.6], nₛ ∈ [0.8, 1.5] |
| Data | 10,000 train, 1,000 val., 1,000 test |
| Folder | data/original (made without a seed) |
| BayesFlow | 2.0.5 (Keras 3.11.1, TensorFlow 2.19.1) |
| Summary net | 1D CNN, filters (32, 64, 32), 32 summaries; already trained in r01_affine |
| Inference net | spline coupling flow, depth 6, MLP 2×128, random permutation |
| Optimiser | Adam, batch 128, gradient clipping 1.5 |
| Learning rate | warm-up to 0.0005, then cosine decay to 0 |
| Epochs | at most 200, patience 50, best weights kept |
| Training | CPU, 15 min, seed 2025 |

| Parameter | Correlation S+ | Correlation A | NRMSE S+ | NRMSE A | Calib. error S+ | Calib. error A | Contraction S+ | Contraction A |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Hubble constant H₀ | 0.965 | **0.982** | 0.131 | **0.078** | 0.058 | **0.019** | 0.935 | **0.977** |
| Matter density Ωₘ | 0.912 | **0.953** | 0.191 | **0.124** | 0.057 | **0.012** | 0.728 | **0.901** |
| Spectral index nₛ | 0.958 | **0.980** | 0.132 | **0.080** | 0.022 | **0.008** | 0.882 | **0.959** |
| *ideal value* | *1* | *1* | *0* | *0* | *0* | *0* | *1* | *1* |

S+ = this run (spline, CNN of A); A = r01_affine (affine).

**What happened.** The best validation loss was -2.04, at epoch 43. From epoch 79 on the losses were NaN (not a number). Early stopping ended the training at epoch 93 of 200, before the learning rate had become small; the weights are those of epoch 43. Training and validation loss stay close there: no overfitting. After epoch 50 the validation loss was more than 2 above the best in 3 epochs. Compared with the run r01_affine, the NRMSE is higher for all three parameters.

![Loss](../../experiments/06_patience_bf205/r02_spline/loss.png)

**Loss:** negative log-likelihood per epoch, training and validation.

![Recovery](../../experiments/06_patience_bf205/r02_spline/evaluation/recovery.png)

**Recovery:** posterior median and interval vs. true value; r = correlation.

![Calibration](../../experiments/06_patience_bf205/r02_spline/evaluation/calibration_ecdf.png)

**Calibration:** rank ECDF minus uniform; a curve inside the grey 95 % band means calibrated posteriors.

![Contraction vs. z-score](../../experiments/06_patience_bf205/r02_spline/evaluation/z_score_contraction.png)

**Contraction vs. z-score:** good posteriors are narrow (contraction near 1) and unbiased (|z| < 2).

---

## Run 6 of 12: `06_patience_bf205 / r03_spline_new_cnn`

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

S = this run (spline, new CNN); A = r01_affine (affine).

**What happened.** The best validation loss was -3.00, at epoch 197. All 200 epochs were used; the weights are those of epoch 197. Training and validation loss stay close there: no overfitting. Compared with the run r01_affine, the NRMSE is higher for all three parameters.

![Loss](../../experiments/06_patience_bf205/r03_spline_new_cnn/loss.png)

**Loss:** negative log-likelihood per epoch, training and validation.

![Recovery](../../experiments/06_patience_bf205/r03_spline_new_cnn/evaluation/recovery.png)

**Recovery:** posterior median and interval vs. true value; r = correlation.

![Calibration](../../experiments/06_patience_bf205/r03_spline_new_cnn/evaluation/calibration_ecdf.png)

**Calibration:** rank ECDF minus uniform; a curve inside the grey 95 % band means calibrated posteriors.

![Contraction vs. z-score](../../experiments/06_patience_bf205/r03_spline_new_cnn/evaluation/z_score_contraction.png)

**Contraction vs. z-score:** good posteriors are narrow (contraction near 1) and unbiased (|z| < 2).

---

## Run 7 of 12: `03_new_data_bf204 / r01_affine`

| | |
|---|---|
| Spectra | linear log₁₀ P(k) from CAMB at z = 0; 256 wavenumbers, log₁₀ k from -4 to 1 (h/Mpc) |
| Noise | Gaussian on log₁₀ P(k), σ = 0.2 |
| Prior | uniform: H₀ ∈ [30, 100], Ωₘ ∈ [0.1, 0.6], nₛ ∈ [0.8, 1.5] |
| Data | 10,000 train, 1,000 val., 1,000 test |
| Folder | data/sim/report_settings_12k (seed 1) |
| BayesFlow | 2.0.4 (Keras 3.11.1, TensorFlow 2.19.1) |
| Summary net | 1D CNN, filters (32, 64, 32), 32 summaries; new |
| Inference net | affine coupling flow, depth 6, MLP 2×128, no permutation |
| Optimiser | Adam, batch 128, gradient clipping 1.5 |
| Learning rate | warm-up to 0.0005, then cosine decay to 0 |
| Epochs | at most 200, patience 50, best weights kept |
| Training | CPU, 12 min, seed 2025 |

| Parameter | Correlation A | Correlation S | NRMSE A | NRMSE S | Calib. error A | Calib. error S | Contraction A | Contraction S |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Hubble constant H₀ | **0.976** | 0.853 | **0.091** | 0.211 | **0.008** | 0.013 | **0.972** | 0.813 |
| Matter density Ωₘ | **0.951** | 0.728 | **0.130** | 0.280 | **0.007** | 0.017 | **0.915** | 0.609 |
| Spectral index nₛ | **0.979** | 0.873 | **0.087** | 0.200 | **0.007** | 0.019 | **0.955** | 0.806 |
| *ideal value* | *1* | *1* | *0* | *0* | *0* | *0* | *1* | *1* |

A = this run (affine); S = r03_spline_new_cnn (spline, new CNN).

**What happened.** The best validation loss was -2.86, at epoch 189. All 200 epochs were used; the weights are those of epoch 189. Training and validation loss stay close there: no overfitting. After epoch 50 the validation loss was more than 2 above the best in 3 epochs. Compared with the run r03_spline_new_cnn, the NRMSE is lower for all three parameters.

![Loss](../../experiments/03_new_data_bf204/r01_affine/loss.png)

**Loss:** negative log-likelihood per epoch, training and validation.

![Recovery](../../experiments/03_new_data_bf204/r01_affine/evaluation/recovery.png)

**Recovery:** posterior median and interval vs. true value; r = correlation.

![Calibration](../../experiments/03_new_data_bf204/r01_affine/evaluation/calibration_ecdf.png)

**Calibration:** rank ECDF minus uniform; a curve inside the grey 95 % band means calibrated posteriors.

![Contraction vs. z-score](../../experiments/03_new_data_bf204/r01_affine/evaluation/z_score_contraction.png)

**Contraction vs. z-score:** good posteriors are narrow (contraction near 1) and unbiased (|z| < 2).

---

## Run 8 of 12: `03_new_data_bf204 / r02_spline`

| | |
|---|---|
| Spectra | linear log₁₀ P(k) from CAMB at z = 0; 256 wavenumbers, log₁₀ k from -4 to 1 (h/Mpc) |
| Noise | Gaussian on log₁₀ P(k), σ = 0.2 |
| Prior | uniform: H₀ ∈ [30, 100], Ωₘ ∈ [0.1, 0.6], nₛ ∈ [0.8, 1.5] |
| Data | 10,000 train, 1,000 val., 1,000 test |
| Folder | data/sim/report_settings_12k (seed 1) |
| BayesFlow | 2.0.4 (Keras 3.11.1, TensorFlow 2.19.1) |
| Summary net | 1D CNN, filters (32, 64, 32), 32 summaries; already trained in r01_affine |
| Inference net | spline coupling flow, depth 6, MLP 2×128, random permutation |
| Optimiser | Adam, batch 128, gradient clipping 1.5 |
| Learning rate | warm-up to 0.0005, then cosine decay to 0 |
| Epochs | at most 200, patience 50, best weights kept |
| Training | CPU, 19 min, seed 2025 |

| Parameter | Correlation S+ | Correlation A | NRMSE S+ | NRMSE A | Calib. error S+ | Calib. error A | Contraction S+ | Contraction A |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Hubble constant H₀ | **0.982** | 0.976 | **0.079** | 0.091 | **0.004** | 0.008 | **0.973** | 0.972 |
| Matter density Ωₘ | 0.951 | 0.951 | **0.128** | 0.130 | 0.009 | **0.007** | **0.917** | 0.915 |
| Spectral index nₛ | **0.982** | 0.979 | **0.081** | 0.087 | 0.010 | **0.007** | **0.960** | 0.955 |
| *ideal value* | *1* | *1* | *0* | *0* | *0* | *0* | *1* | *1* |

S+ = this run (spline, CNN of A); A = r01_affine (affine).

**What happened.** The best validation loss was -2.94, at epoch 196. All 200 epochs were used; the weights are those of epoch 196. Training and validation loss stay close there: no overfitting. After epoch 50 the validation loss was more than 2 above the best in 7 epochs. Compared with the run r01_affine, the NRMSE is lower for all three parameters.

![Loss](../../experiments/03_new_data_bf204/r02_spline/loss.png)

**Loss:** negative log-likelihood per epoch, training and validation.

![Recovery](../../experiments/03_new_data_bf204/r02_spline/evaluation/recovery.png)

**Recovery:** posterior median and interval vs. true value; r = correlation.

![Calibration](../../experiments/03_new_data_bf204/r02_spline/evaluation/calibration_ecdf.png)

**Calibration:** rank ECDF minus uniform; a curve inside the grey 95 % band means calibrated posteriors.

![Contraction vs. z-score](../../experiments/03_new_data_bf204/r02_spline/evaluation/z_score_contraction.png)

**Contraction vs. z-score:** good posteriors are narrow (contraction near 1) and unbiased (|z| < 2).

---

## Run 9 of 12: `03_new_data_bf204 / r03_spline_new_cnn`

| | |
|---|---|
| Spectra | linear log₁₀ P(k) from CAMB at z = 0; 256 wavenumbers, log₁₀ k from -4 to 1 (h/Mpc) |
| Noise | Gaussian on log₁₀ P(k), σ = 0.2 |
| Prior | uniform: H₀ ∈ [30, 100], Ωₘ ∈ [0.1, 0.6], nₛ ∈ [0.8, 1.5] |
| Data | 10,000 train, 1,000 val., 1,000 test |
| Folder | data/sim/report_settings_12k (seed 1) |
| BayesFlow | 2.0.4 (Keras 3.11.1, TensorFlow 2.19.1) |
| Summary net | 1D CNN, filters (32, 64, 32), 32 summaries; new |
| Inference net | spline coupling flow, depth 6, MLP 2×128, random permutation |
| Optimiser | Adam, batch 128, gradient clipping 1.5 |
| Learning rate | warm-up to 0.0005, then cosine decay to 0 |
| Epochs | at most 200, patience 50, best weights kept |
| Training | CPU, 19 min, seed 2025 |

| Parameter | Correlation S | Correlation A | NRMSE S | NRMSE A | Calib. error S | Calib. error A | Contraction S | Contraction A |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Hubble constant H₀ | 0.853 | **0.976** | 0.211 | **0.091** | 0.013 | **0.008** | 0.813 | **0.972** |
| Matter density Ωₘ | 0.728 | **0.951** | 0.280 | **0.130** | 0.017 | **0.007** | 0.609 | **0.915** |
| Spectral index nₛ | 0.873 | **0.979** | 0.200 | **0.087** | 0.019 | **0.007** | 0.806 | **0.955** |
| *ideal value* | *1* | *1* | *0* | *0* | *0* | *0* | *1* | *1* |

S = this run (spline, new CNN); A = r01_affine (affine).

**What happened.** The best validation loss was -2.06, at epoch 189. All 200 epochs were used; the weights are those of epoch 189. Training and validation loss stay close there: no overfitting. After epoch 50 the validation loss was more than 2 above the best in 1 epoch. Compared with the run r01_affine, the NRMSE is higher for all three parameters.

![Loss](../../experiments/03_new_data_bf204/r03_spline_new_cnn/loss.png)

**Loss:** negative log-likelihood per epoch, training and validation.

![Recovery](../../experiments/03_new_data_bf204/r03_spline_new_cnn/evaluation/recovery.png)

**Recovery:** posterior median and interval vs. true value; r = correlation.

![Calibration](../../experiments/03_new_data_bf204/r03_spline_new_cnn/evaluation/calibration_ecdf.png)

**Calibration:** rank ECDF minus uniform; a curve inside the grey 95 % band means calibrated posteriors.

![Contraction vs. z-score](../../experiments/03_new_data_bf204/r03_spline_new_cnn/evaluation/z_score_contraction.png)

**Contraction vs. z-score:** good posteriors are narrow (contraction near 1) and unbiased (|z| < 2).

---

## Run 10 of 12: `04_new_data_bf205 / r01_affine`

| | |
|---|---|
| Spectra | linear log₁₀ P(k) from CAMB at z = 0; 256 wavenumbers, log₁₀ k from -4 to 1 (h/Mpc) |
| Noise | Gaussian on log₁₀ P(k), σ = 0.2 |
| Prior | uniform: H₀ ∈ [30, 100], Ωₘ ∈ [0.1, 0.6], nₛ ∈ [0.8, 1.5] |
| Data | 10,000 train, 1,000 val., 1,000 test |
| Folder | data/sim/report_settings_12k (seed 1) |
| BayesFlow | 2.0.5 (Keras 3.11.1, TensorFlow 2.19.1) |
| Summary net | 1D CNN, filters (32, 64, 32), 32 summaries; new |
| Inference net | affine coupling flow, depth 6, MLP 2×128, no permutation |
| Optimiser | Adam, batch 128, gradient clipping 1.5 |
| Learning rate | warm-up to 0.0005, then cosine decay to 0 |
| Epochs | at most 200, patience 50, best weights kept |
| Training | CPU, 13 min, seed 2025 |

| Parameter | Correlation A | Correlation S | NRMSE A | NRMSE S | Calib. error A | Calib. error S | Contraction A | Contraction S |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Hubble constant H₀ | 0.978 | **0.979** | 0.086 | **0.085** | 0.018 | **0.009** | **0.970** | 0.963 |
| Matter density Ωₘ | **0.951** | 0.949 | **0.130** | 0.131 | 0.010 | **0.008** | 0.902 | **0.907** |
| Spectral index nₛ | 0.979 | **0.981** | 0.086 | **0.082** | 0.006 | **0.005** | 0.959 | **0.961** |
| *ideal value* | *1* | *1* | *0* | *0* | *0* | *0* | *1* | *1* |

A = this run (affine); S = r03_spline_new_cnn (spline, new CNN).

**What happened.** The best validation loss was -2.88, at epoch 197. All 200 epochs were used; the weights are those of epoch 197. Training and validation loss stay close there: no overfitting. Compared with the run r03_spline_new_cnn, the NRMSE is lower for 1 of 3 parameters.

![Loss](../../experiments/04_new_data_bf205/r01_affine/loss.png)

**Loss:** negative log-likelihood per epoch, training and validation.

![Recovery](../../experiments/04_new_data_bf205/r01_affine/evaluation/recovery.png)

**Recovery:** posterior median and interval vs. true value; r = correlation.

![Calibration](../../experiments/04_new_data_bf205/r01_affine/evaluation/calibration_ecdf.png)

**Calibration:** rank ECDF minus uniform; a curve inside the grey 95 % band means calibrated posteriors.

![Contraction vs. z-score](../../experiments/04_new_data_bf205/r01_affine/evaluation/z_score_contraction.png)

**Contraction vs. z-score:** good posteriors are narrow (contraction near 1) and unbiased (|z| < 2).

---

## Run 11 of 12: `04_new_data_bf205 / r02_spline`

| | |
|---|---|
| Spectra | linear log₁₀ P(k) from CAMB at z = 0; 256 wavenumbers, log₁₀ k from -4 to 1 (h/Mpc) |
| Noise | Gaussian on log₁₀ P(k), σ = 0.2 |
| Prior | uniform: H₀ ∈ [30, 100], Ωₘ ∈ [0.1, 0.6], nₛ ∈ [0.8, 1.5] |
| Data | 10,000 train, 1,000 val., 1,000 test |
| Folder | data/sim/report_settings_12k (seed 1) |
| BayesFlow | 2.0.5 (Keras 3.11.1, TensorFlow 2.19.1) |
| Summary net | 1D CNN, filters (32, 64, 32), 32 summaries; already trained in r01_affine |
| Inference net | spline coupling flow, depth 6, MLP 2×128, random permutation |
| Optimiser | Adam, batch 128, gradient clipping 1.5 |
| Learning rate | warm-up to 0.0005, then cosine decay to 0 |
| Epochs | at most 200, patience 50, best weights kept |
| Training | CPU, 12 min, seed 2025 |

| Parameter | Correlation S+ | Correlation A | NRMSE S+ | NRMSE A | Calib. error S+ | Calib. error A | Contraction S+ | Contraction A |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Hubble constant H₀ | 0.973 | **0.978** | 0.101 | **0.086** | **0.010** | 0.018 | 0.966 | **0.970** |
| Matter density Ωₘ | 0.946 | **0.951** | 0.154 | **0.130** | 0.011 | **0.010** | 0.844 | **0.902** |
| Spectral index nₛ | 0.977 | **0.979** | 0.110 | **0.086** | 0.006 | 0.006 | 0.923 | **0.959** |
| *ideal value* | *1* | *1* | *0* | *0* | *0* | *0* | *1* | *1* |

S+ = this run (spline, CNN of A); A = r01_affine (affine).

**What happened.** The best validation loss was -2.28, at epoch 58. Early stopping ended the training at epoch 108 of 200, before the learning rate had become small; the weights are those of epoch 58. Training and validation loss stay close there: no overfitting. After epoch 50 the validation loss was more than 2 above the best in 4 epochs. Compared with the run r01_affine, the NRMSE is higher for all three parameters.

![Loss](../../experiments/04_new_data_bf205/r02_spline/loss.png)

**Loss:** negative log-likelihood per epoch, training and validation.

![Recovery](../../experiments/04_new_data_bf205/r02_spline/evaluation/recovery.png)

**Recovery:** posterior median and interval vs. true value; r = correlation.

![Calibration](../../experiments/04_new_data_bf205/r02_spline/evaluation/calibration_ecdf.png)

**Calibration:** rank ECDF minus uniform; a curve inside the grey 95 % band means calibrated posteriors.

![Contraction vs. z-score](../../experiments/04_new_data_bf205/r02_spline/evaluation/z_score_contraction.png)

**Contraction vs. z-score:** good posteriors are narrow (contraction near 1) and unbiased (|z| < 2).

---

## Run 12 of 12: `04_new_data_bf205 / r03_spline_new_cnn`

| | |
|---|---|
| Spectra | linear log₁₀ P(k) from CAMB at z = 0; 256 wavenumbers, log₁₀ k from -4 to 1 (h/Mpc) |
| Noise | Gaussian on log₁₀ P(k), σ = 0.2 |
| Prior | uniform: H₀ ∈ [30, 100], Ωₘ ∈ [0.1, 0.6], nₛ ∈ [0.8, 1.5] |
| Data | 10,000 train, 1,000 val., 1,000 test |
| Folder | data/sim/report_settings_12k (seed 1) |
| BayesFlow | 2.0.5 (Keras 3.11.1, TensorFlow 2.19.1) |
| Summary net | 1D CNN, filters (32, 64, 32), 32 summaries; new |
| Inference net | spline coupling flow, depth 6, MLP 2×128, random permutation |
| Optimiser | Adam, batch 128, gradient clipping 1.5 |
| Learning rate | warm-up to 0.0005, then cosine decay to 0 |
| Epochs | at most 200, patience 50, best weights kept |
| Training | CPU, 21 min, seed 2025 |

| Parameter | Correlation S | Correlation A | NRMSE S | NRMSE A | Calib. error S | Calib. error A | Contraction S | Contraction A |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Hubble constant H₀ | **0.979** | 0.978 | **0.085** | 0.086 | **0.009** | 0.018 | 0.963 | **0.970** |
| Matter density Ωₘ | 0.949 | **0.951** | 0.131 | **0.130** | **0.008** | 0.010 | **0.907** | 0.902 |
| Spectral index nₛ | **0.981** | 0.979 | **0.082** | 0.086 | **0.005** | 0.006 | **0.961** | 0.959 |
| *ideal value* | *1* | *1* | *0* | *0* | *0* | *0* | *1* | *1* |

S = this run (spline, new CNN); A = r01_affine (affine).

**What happened.** The best validation loss was -2.95, at epoch 196. All 200 epochs were used; the weights are those of epoch 196. Training and validation loss stay close there: no overfitting. After epoch 50 the validation loss was more than 2 above the best in 5 epochs. Compared with the run r01_affine, the NRMSE is lower for 2 of 3 parameters.

![Loss](../../experiments/04_new_data_bf205/r03_spline_new_cnn/loss.png)

**Loss:** negative log-likelihood per epoch, training and validation.

![Recovery](../../experiments/04_new_data_bf205/r03_spline_new_cnn/evaluation/recovery.png)

**Recovery:** posterior median and interval vs. true value; r = correlation.

![Calibration](../../experiments/04_new_data_bf205/r03_spline_new_cnn/evaluation/calibration_ecdf.png)

**Calibration:** rank ECDF minus uniform; a curve inside the grey 95 % band means calibrated posteriors.

![Contraction vs. z-score](../../experiments/04_new_data_bf205/r03_spline_new_cnn/evaluation/z_score_contraction.png)

**Contraction vs. z-score:** good posteriors are narrow (contraction near 1) and unbiased (|z| < 2).
