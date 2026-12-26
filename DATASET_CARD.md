---
language:
- en
license: cc-by-4.0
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

## Dataset Summary

**Biocircuit-Regimes-Bench** provides **560,000 deterministic `float64` ODE parameterizations** (7 synthetic genetic circuits $\times$ 80,000 scrambled Sobol samples) and **35,000 Chemical Langevin SDE evaluations** (7 circuits $\times$ 5,000 samples $\times$ 8 Brownian replicates).

Trajectories were integrated in native IEEE-754 `float64` (`jax_enable_x64=True`) on an NVIDIA A100 GPU with `diffrax.Kvaerno5`, multi-initial-condition basin probing, and `jax.jacfwd` equilibrium Jacobians. Each row includes a mutually exclusive dynamical regime label, extracted physical observables, and both In-Distribution (`split_id`) and upper-15% OOD-parameter (`split_ood`) split assignments.

## Supported Tasks

1. **Bifurcation & Regime Classification (`split_id` / `split_ood`)**: Map circuit rate/cooperativity parameters to dynamical phase labels, testing both interpolation and upper-tail parameter extrapolation.
2. **Closed-Loop Inverse Parameter Design**: Generate parameters conditioned on a target regime and physical observable (`osc_period`, `ss_separation`, `peak_amplitude`), verified by ground-truth ODE re-simulation.
3. **Host-Resource Burden Analysis**: Quantify how transcription resource competition ($c_r$) and protein growth burden ($\kappa_b$) erode functional regimes and induce host growth arrest ($\mu/\mu_0 < 0.15$).
4. **Stochastic Replicate Dispersion (`*_sde` configs)**: Evaluate sensitivity to multiplicative demographic noise ($\sigma = 0.08$).

## Dataset Structure

### Subsets (80,000 ODE rows + 5,000 SDE rows per circuit)

| Config | ODE Dim | Parameters | OOD Axis (Top 15%) | Primary Functional Regime Fraction | Burden Collapse |
| :--- | :---: | :--- | :---: | :---: | :---: |
| `toggle_switch` | 2 | `alpha1, alpha2, n1, n2, gamma2, beta0` | `n1` | `bistable`: 26.08% | — |
| `repressilator` | 6 | `alpha, beta, n, beta0, delta` | `n` | `sustained_oscillation`: 69.54% | — |
| `i1_ffl` | 2 | `beta_Y, beta_Z, gamma_Y, K_xy, K_xz, K_yz, n_x, n_y, beta0, fold_X` | `fold_X` | `adaptation_pulse`: 21.48% | — |
| `auto_activator` | 1 | `alpha, K, n, beta0` | `n` | `bistable`: 30.92% | — |
| `activator_repressor` | 2 | `alpha_A, alpha_R, gamma_R, K_R, K_AR, n_A, n_R, beta_A, beta_R` | `alpha_A` | `bistable`: 15.74%, `sustained_oscillation`: 3.79% | — |
| `burden_toggle` | 2 | `alpha1, alpha2, n1, n2, beta0, c_r, kappa_b` | `kappa_b` | `bistable`: 20.48% | 12.56% |
| `burden_repressilator` | 6 | `alpha, beta, n, beta0, c_r, kappa_b` | `kappa_b` | `sustained_oscillation`: 40.23% | 23.36% |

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

Companion `*_sde.parquet` files add `sde_between_rep_cv`, `sde_within_rep_amp`, `sde_switching_fraction`, and `sde_mean_tail_std`. Optional compressed trajectory shards (`trajectories/<circuit_id>/traj_*.parquet`) store 64-point `float32` primary observable traces (`traj_64`).

## Analytical Verification

Solver and classifier outputs passed 6 analytical boundary checkpoints (`tests/verify_bifurcations.py`):
1. **Toggle Switch Pitchfork**: $\alpha_c(n) = n / (n-1)^{1+1/n}$ ($\alpha_c(2) = 2.0$, $\alpha_c(3) = 1.1906$, no bistability for $n \le 1$).
2. **Repressilator Hopf**: $X_c(\beta) = \frac{(1+\beta)^2}{3\beta}(\sqrt{1 + \frac{12\beta}{(1+\beta)^2}} - 1)$ ($n=2, \beta=1 \Rightarrow \alpha_c = 3\sqrt{2} \approx 4.2426$).
3. **I1-FFL Steady State & Adaptation**: Numerical steady-state relative error $1.34 \times 10^{-8}$; 0.000% false-positive bistability or oscillation across 80,000 samples.
4. **Auto-Activator Saddle-Node & Cusp**: $\alpha_c(2) = 2.0$ ($\beta_0=0$) and exact $n=2$ cusp $(8/(3\sqrt{3}), 1/(3\sqrt{3}))$.
5. **Activator–Repressor 2D Hopf**: Verified $\text{Tr}(J) = J_{AA} - \gamma_R = 0$, $\det(J) > 0$.
6. **Host-Burden Limits**: Verified zero-load bistability/oscillation and growth-arrest collapse ($\mu/\mu_0 < 0.15$) at high $\kappa_b$.

## Reference Baselines (v0.1.0, All-Label Macro-F1)

| Circuit | XGB ID F1 | XGB OOD F1 | ResMLP ID F1 | ResMLP OOD F1 | cVAE ODE Success | cVAE Med. Rel. Err |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `toggle_switch` | 0.9571 | 0.9596 | 0.9760 | 0.9748 | 99.22% | 0.1135 |
| `repressilator` | 0.9096 | 0.8670 | 0.9034 | 0.8566 | 99.61% | 0.0320 |
| `i1_ffl` | 0.8573 | 0.8719 | 0.9480 | 0.9557 | 97.66% | 0.4610 |
| `auto_activator` | 0.9752 | 0.9785 | 0.9903 | 0.9658 | 99.61% | 0.0276 |
| `activator_repressor` | 0.5807 | 0.5402 | 0.7281 | 0.7013 | 93.75% | 0.0847 |
| `burden_toggle` | 0.7983 | 0.6653 | 0.7949 | 0.7455 | 99.22% | 0.1376 |
| `burden_repressilator` | 0.7356 | 0.4658 | 0.7569 | 0.6491 | 94.53% | 0.0435 |

## Limitations & Known Caveats

- **Dimensionless Formulation**: Equations use dimensionless Hill-kinetics timescales; wet-lab mapping requires rescaling by host doubling time and promoter strength.
- **Burden vs. Classic Parameter Domains**: `burden_toggle` and `burden_repressilator` drop asymmetry parameters (`gamma2`, `delta`) and use `0.1 + mu` / `0.1*beta + mu` decay terms (at zero load, `burden_repressilator` reduces to Elowitz–Leibler rescaled only at `beta = 1`). For matched-domain burden analysis, condition on `kappa_b` and `c_r` within each burden subset.
- **Artifact Labels in Macro-F1**: Rare numerical-artifact rows (`unconverged_transient`: 0.001%–0.76%, `diverged`: 0.009% in `activator_repressor`) are kept explicitly in the Parquet files. Filter them out when evaluating physical-regime classification Macro-F1.
- **SDE Sub-Benchmark**: `sde_switching_fraction` measures replicate tail dispersion (`|mean_r - median| > 0.3 * mean_level`), not strictly multistable switching on monostable circuits (`i1_ffl`). In `repressilator_sde.parquet`, a few high-$\alpha$ fixed-step (`dt = 0.05`) paths overflowed to `Inf`; filter `np.isfinite(sde_between_rep_cv)` or use median CV.

## Usage Example

```python
from datasets import load_dataset

# Replace <org-or-user> with your published Hugging Face namespace
ds = load_dataset("<org-or-user>/biocircuit-regimes-bench", "burden_repressilator")
df = ds["train"].to_pandas()
phys_df = df[~df["regime_label"].isin(["diverged", "unconverged_transient"])]
ood_test = phys_df[phys_df["split_ood"] == "ood_test"]
```

## License

Distributed under **CC-BY-4.0**.
