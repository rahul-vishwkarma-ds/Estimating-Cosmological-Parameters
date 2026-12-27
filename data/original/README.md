# Data of the project report

| File | Spectra |
|---|---|
| `training_data.pkl` | 10 000 |
| `validation_data.pkl` | 1000 |
| `test_data.pkl` | 1000 |
| `new_test_data_100.pkl` | 100, simulated later with the same settings; not used by the scripts |

Each file is a dict of arrays: `H0`, `Omega_m`, `n_s` with shape (n, 1) and `log_P_k_noisy` with shape
(n, 256, 1). The simulator settings are the defaults in `configs/simulator.yaml` and `configs/prior.yaml`.

The data was simulated without a seed, so these exact files cannot be made again. That is why they are in
git. `tests/regression/test_simulator.py` checks that they agree with the simulator. New data sets
(`scripts/simulate.py`) record their seed.
