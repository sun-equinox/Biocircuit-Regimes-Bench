---
language:
- en
- zh
license: cc-by-nc-sa-4.0
pretty_name: Biocircuit-Regimes-Bench
size_categories:
- 100K<n<1M
task_categories:
- tabular-classification
- tabular-regression
- other
tags:
- synthetic-biology
- sciml
- dynamical-systems
- bifurcation
- differential-equations
- inverse-design
- neural-operators
- jax
- diffrax
configs:
- config_name: toggle_switch
  data_files: "data/toggle_switch.parquet"
- config_name: repressilator
  data_files: "data/repressilator.parquet"
- config_name: i1_ffl
  data_files: "data/i1_ffl.parquet"
- config_name: auto_activator
  data_files: "data/auto_activator.parquet"
- config_name: activator_repressor
  data_files: "data/activator_repressor.parquet"
- config_name: burden_toggle
  data_files: "data/burden_toggle.parquet"
- config_name: burden_repressilator
  data_files: "data/burden_repressilator.parquet"
- config_name: toggle_switch_sde
  data_files: "data/toggle_switch_sde.parquet"
- config_name: repressilator_sde
  data_files: "data/repressilator_sde.parquet"
- config_name: i1_ffl_sde
  data_files: "data/i1_ffl_sde.parquet"
- config_name: auto_activator_sde
  data_files: "data/auto_activator_sde.parquet"
- config_name: activator_repressor_sde
  data_files: "data/activator_repressor_sde.parquet"
- config_name: burden_toggle_sde
  data_files: "data/burden_toggle_sde.parquet"
- config_name: burden_repressilator_sde
  data_files: "data/burden_repressilator_sde.parquet"
---

# Dataset Card for Biocircuit-Regimes-Bench

**English** | [简体中文](https://github.com/sun-equinox/Biocircuit-Regimes-Bench/blob/main/DATASET_CARD_ZH.md)

## Dataset Summary

**Biocircuit-Regimes-Bench** provides **560,000 deterministic `float64` ODE parameterizations** (7 synthetic genetic circuits $\times$ 80,000 scrambled Sobol samples), paired 64-point `float32` primary observable trajectories, and **35,000 Itô Chemical Langevin SDE evaluations** (7 circuits $\times$ 5,000 samples $\times$ 8 Brownian replicates = 280,000 paths, **100.0% finite**).

> **中文简介**：本数据集包含 7 类合成基因电路的 **560,000 组双精度（`float64`）确定性 ODE 样本**、64 点压缩轨迹及 **35,000 组无数值溢出的随机噪声鲁棒性样本（基于化学朗之万方程 / Itô CLE）**，覆盖相态分类、OOD 参数外推、神经网络轨迹代理、宿主资源负担侵蚀与 ODE 闭环验证逆向设计。完整中文说明请见 [DATASET_CARD_ZH.md](https://github.com/sun-equinox/Biocircuit-Regimes-Bench/blob/main/DATASET_CARD_ZH.md)。

Trajectories were integrated in native IEEE-754 `float64` (`jax_enable_x64=True`) on an NVIDIA A100 GPU with `diffrax.Kvaerno5` (ODEs) and `diffrax.Euler` (Itô Euler–Maruyama SDEs), multi-initial-condition basin probing, and `jax.jacfwd` equilibrium Jacobians. Each row includes a mutually exclusive dynamical regime label, extracted physical observables, and both In-Distribution (`split_id`) and upper-15% OOD-parameter (`split_ood`) split assignments.

## Supported Tasks

1. **Bifurcation & Regime Classification (`split_id` / `split_ood`)**: Map circuit rate/cooperativity parameters to dynamical phase labels, testing both interpolation and upper-tail parameter extrapolation.
2. **Closed-Loop Inverse Parameter Design**: Generate parameters conditioned on a target regime and physical observable (`osc_period`, `ss_separation`, `peak_amplitude`), verified by ground-truth ODE re-simulation.
3. **Neural Trajectory Surrogate Modeling (`traj_64`)**: Predict 64-point time-series dynamics directly from parameters across both ID and OOD regimes, stressing limit-cycle phase accuracy.
4. **Matched-Domain Host-Resource Burden Analysis**: Quantify how transcription resource competition ($c_r$) and protein growth burden ($\kappa_b$) erode functional regimes and induce host growth arrest ($\mu/\mu_0 < 0.15$).
5. **Stochastic Noise Robustness (`*_sde` configs)**: Evaluate demographic-noise dispersion and noise-induced bistable basin switching ($\sigma = 0.08$).

## Dataset Structure

### Subsets (80,000 ODE rows + 5,000 SDE rows per circuit)

| Config | ODE Dim | Parameters | OOD Axis (Top 15%) | Primary Functional Regime Fraction | Burden Collapse |
| :--- | :---: | :--- | :---: | :---: | :---: |
| `toggle_switch` | 2 | `alpha1, alpha2, n1, n2, gamma2, beta0` | `n1` | `bistable`: 26.08% | — |
| `repressilator` | 6 | `alpha, beta, n, beta0, delta` | `n` | `sustained_oscillation`: 69.54% | — |
| `i1_ffl` | 2 | `beta_Y, beta_Z, gamma_Y, K_xy, K_xz, K_yz, n_x, n_y, beta0, fold_X` | `fold_X` | `adaptation_pulse`: 21.48% | — |
| `auto_activator` | 1 | `alpha, K, n, beta0` | `n` | `bistable`: 30.92% | — |
| `activator_repressor` | 2 | `alpha_A, alpha_R, gamma_R, K_R, K_AR, n_A, n_R, beta_A, beta_R` | `alpha_A` | `bistable`: 15.74%, `sustained_oscillation`: 3.79% | — |
| `burden_toggle` | 2 | `alpha1, alpha2, n1, n2, beta0, c_r, kappa_b` | `kappa_b` | `bistable`: 20.48% (near-zero ref: 27.64% $\to$ high load: 12.34%, **-55.37%**) | 12.56% (high load: 42.70%) |
| `burden_repressilator` | 6 | `alpha, beta, n, beta0, c_r, kappa_b` | `kappa_b` | `sustained_oscillation`: 40.23% (near-zero ref: 66.30% $\to$ high load: 13.64%, **-79.43%**) | 23.36% (high load: 62.94%) |

### Parquet Schema

Every `data/<circuit_id>.parquet` file contains:
- `sample_id` (`int64`): Deterministic Sobol index (`0..79999`).
- `circuit_id` (`string`): Circuit identifier.
- Circuit parameters (`float64`): Scrambled Sobol samples (`log10`-uniform for rates/affinities/burden, linear-uniform for Hill cooperativity $n$).
- `regime_label` (`string`): One of `{monostable, bistable, sustained_oscillation, damped_oscillation, adaptation_pulse, burden_collapse, diverged, unconverged_transient}`.
- Observables (`float64` / `int64`): `num_steady_states`, `ss_separation`, `basin_fraction`, `osc_period`, `osc_amplitude`, `dominant_freq`, `amp_decay_ratio`, `peak_time`, `peak_amplitude`, `adaptation_sensitivity`, `adaptation_precision`, `adaptation_error`, `final_growth_ratio`, `jac_max_real_eig`, `jac_imag_at_max_real`, `jacobian_eig_sign`.
- Splits (`string`):
  - `split_id`: Stratified 80% `train` / 10% `val` / 10% `test`.
  - `split_ood`: Upper-15% `ood_test` on the designated OOD parameter; remaining 85% split 88% `ood_train` / 12% `ood_val`.

Companion `*_sde.parquet` files (v0.2, Itô Euler–Maruyama, 100.0% finite) add `sde_finite_fraction`, `sde_between_rep_cv`, `sde_within_rep_amp`, `sde_tail_dispersion_fraction` (aliased as `sde_switching_fraction`), `sde_basin_switching_rate`, and `sde_mean_tail_std`. Compressed trajectory shards (`trajectories/<circuit_id>/traj_*.parquet`) store 64-point `float32` primary observable traces (`traj_64`).

## Analytical Verification

Solver and classifier outputs passed 6 analytical boundary checkpoints (`tests/verify_bifurcations.py`):
1. **Toggle Switch Pitchfork**: $\alpha_c(n) = n / (n-1)^{1+1/n}$ ($\alpha_c(2) = 2.0$, $\alpha_c(3) = 1.1906$, no bistability for $n \le 1$).
2. **Repressilator Hopf**: $X_c(\beta) = \frac{(1+\beta)^2}{3\beta}(\sqrt{1 + \frac{12\beta}{(1+\beta)^2}} - 1)$ ($n=2, \beta=1 \Rightarrow \alpha_c = 3\sqrt{2} \approx 4.2426$).
3. **I1-FFL Steady State & Adaptation**: Numerical steady-state relative error $1.34 \times 10^{-8}$; 0.000% false-positive bistability or oscillation across 80,000 samples.
4. **Auto-Activator Saddle-Node & Cusp**: $\alpha_c(2) = 2.0$ ($\beta_0=0$) and exact $n=2$ cusp $(8/(3\sqrt{3}), 1/(3\sqrt{3}))$.
5. **Activator–Repressor 2D Hopf**: Verified $\text{Tr}(J) = J_{AA} - \gamma_R = 0$, $\det(J) > 0$.
6. **Host-Burden Limits**: Verified zero-load bistability/oscillation and growth-arrest collapse ($\mu/\mu_0 < 0.15$) at high $\kappa_b$.

## Reference Baselines & SDE Summary (v0.2.0)

Physical-regime classification (`exclude_artifacts=True`, validation early stopping), ODE-verified cVAE inverse design, 64-point trajectory surrogate (ResMLP + Conv1D), and 35k Itô SDE robustness:

| Circuit | XGB ID / OOD F1 | ResMLP ID / OOD F1 | cVAE ODE Success (Med. Err) | Traj. Surrogate ID / OOD Med. Rel. $L_2$ | SDE Tail Disp. / Bistable Switch (Med. CV) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `toggle_switch` | 0.9592 / 0.9613 | 0.9803 / 0.9729 | 99.22% (11.35%) | 0.0666 / 0.0970 | 0.94% / 2.54% (0.0049) |
| `repressilator` | 0.9701 / 0.9190 | 0.9736 / 0.9123 | 99.61% (3.20%) | 0.5332 / 0.6466 | 0.22% / — (0.0160) |
| `i1_ffl` | 0.8635 / 0.8764 | 0.9585 / 0.9613 | 97.66% (46.10%) | 0.1158 / 0.1540 | 1.72% / 0.00% (0.0369) |
| `auto_activator` | 0.9765 / 0.9780 | 0.9928 / 0.9928 | 99.61% (2.76%) | 0.1966 / 0.5084 | 4.51% / 2.34% (0.0407) |
| `activator_repressor` | 0.8396 / 0.7827 | 0.9202 / 0.9207 | 93.75% (8.47%) | 0.5000 / 0.4558 | 5.26% / 7.40% (0.0678) |
| `burden_toggle` | 0.8159 / 0.6667 | 0.8295 / 0.7678 | 99.22% (13.76%) | 0.0916 / 0.1447 | 2.15% / 2.92% (0.0116) |
| `burden_repressilator` | 0.9262 / 0.5887 | 0.9606 / 0.8159 | 94.53% (4.35%) | 0.5237 / 0.6029 | 8.18% / — (0.0206) |

## Limitations & Known Caveats

- **Dimensionless Formulation**: Equations use dimensionless Hill-kinetics timescales; wet-lab mapping requires rescaling by host doubling time and promoter strength.
- **Burden vs. Classic Parameter Domains**: `burden_toggle` and `burden_repressilator` drop asymmetry parameters (`gamma2`, `delta`) and use `0.1 + mu` / `0.1*beta + mu` decay terms (at zero load, `burden_repressilator` reduces to Elowitz–Leibler rescaled only at `beta = 1`). Use `compute_matched_domain_burden_erosion` to slice `kappa_b` and `c_r` inside each burden shard.
- **Artifact Labels**: Rare numerical-artifact rows (`unconverged_transient`: 0.001%–0.76%, `diverged`: 0.009% in `activator_repressor`) are kept explicitly in the Parquet files; filter them when evaluating physical-regime Macro-F1.
- **SDE Sub-Benchmark Interpretation**: v0.2 `*_sde.parquet` files use Itô Euler–Maruyama (`diffrax.Euler()`, `dt = 0.005 / 0.01`) with **100.0% finite paths** (replacing v0.1 `ReversibleHeun`). On `bistable` rows, `sde_basin_switching_rate` measures cross-basin transitions; on `sustained_oscillation` rows, end-window clustering reflects Brownian phase desynchronization along the limit cycle rather than multistable switching.

## Usage Example

```python
from datasets import load_dataset

# Source code & baselines: https://github.com/sun-equinox/Biocircuit-Regimes-Bench
ds = load_dataset("sun-equinox/biocircuit-regimes-bench", "burden_repressilator")
df = ds["train"].to_pandas()
phys_df = df[~df["regime_label"].isin(["diverged", "unconverged_transient"])]
ood_test = phys_df[phys_df["split_ood"] == "ood_test"]
```

## License

Distributed under **CC-BY-NC-SA-4.0** (Attribution-NonCommercial-ShareAlike 4.0 International). Companion repository code is licensed under **PolyForm Noncommercial License 1.0.0** (`PolyForm-Noncommercial-1.0.0`). Future releases may be re-licensed under more permissive terms by the copyright holder (`sun-equinox`).
