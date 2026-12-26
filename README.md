# Biocircuit-Regimes-Bench

[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Precision: float64](https://img.shields.io/badge/Precision-IEEE%20float64-0284C7)](#solver-configuration)

**Biocircuit-Regimes-Bench** is an open benchmark dataset for synthetic biological circuit dynamical phase diagrams, bifurcation classification, host-resource burden collapse, and ODE-verified inverse parameter design.

It contains **560,000 deterministic `float64` multi-initial-condition ODE parameterizations** (7 circuits $\times$ 80,000 scrambled Sobol samples) and **35,000 Chemical Langevin SDE evaluations** (7 circuits $\times$ 5,000 samples $\times$ 8 Brownian replicates), paired with analytical bifurcation unit checks and reference SciML baselines. Parameter sampling follows the log-parameter operational regime framing of Liu, Ren & Xiao (*bioRxiv*, Jan 2026, *Evaluating valid parameter regimes for biocircuits*).

---

## 1. Dataset Summary (v0.1.0)

Each circuit shard (`80,000` rows) provides biological parameters, a mutually exclusive `regime_label`, physical observables (oscillation period/amplitude, steady-state separation, adaptation metrics, host growth ratio $\mu/\mu_0$, endpoint Jacobian eigenvalues), stratified In-Distribution (`split_id`, 80/10/10) and upper-15% OOD-parameter (`split_ood`) splits, plus 64-point `float32` downsampled trajectories.

| Circuit ID | Dim / Params | A100 Time | Monostable | Bistable | Sustained Osc. | Damped Osc. | Adapt. Pulse | Burden Collapse | Unconv. / Div. |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `toggle_switch` | 2D / 6p | 0.9 min | 73.92% | 26.08% | — | — | — | — | 0.00% |
| `repressilator` | 6D / 5p | 23.3 min | 8.77% | — | 69.54% | 21.15% | — | — | 0.54% |
| `i1_ffl` | 2D / 10p | 1.4 min | 78.52% | 0.00% | 0.00% | — | 21.48% | — | 0.00% |
| `auto_activator` | 1D / 4p | 3.0 min | 69.08% | 30.92% | — | — | — | — | 0.001% |
| `activator_repressor` | 2D / 9p | 28.9 min | 71.48% | 15.74% | 3.79% | 8.23% | — | — | 0.77% |
| `burden_toggle` | 2D / 7p | 3.8 min | 66.80% | 20.48% | — | 0.17% | — | 12.56% | 0.001% |
| `burden_repressilator` | 6D / 6p | 22.3 min | 22.93% | — | 40.23% | 13.44% | — | 23.36% | 0.04% |

*Total ODE runtime: 83.7 minutes on a single NVIDIA A100 GPU (`diffrax.Kvaerno5`, `jax_enable_x64=True`). Solver convergence: 99.999% (7 diverged runs out of 560,000, all in `activator_repressor`).*

> **Domain comparison note**: `burden_toggle` and `burden_repressilator` omit asymmetry parameters (`gamma2`, `delta`), start Hill cooperativity at `n >= 1.0` for `burden_toggle`, and include basal + growth dilution decay (`0.1 + mu` / `0.1*beta + mu`). Comparing overall regime fractions against `toggle_switch` / `repressilator` reflects both host-burden coupling and these model/box differences; for strictly matched-domain burden erosion, slice `kappa_b` and `c_r` within each burden shard directly.

---

## 2. Reference Baselines

### Baseline 1: Regime Classification (ID vs. OOD-Parameter Extrapolation)

Evaluated on v0.1.0 raw `regime_label` (Macro-F1):

| Circuit ID | OOD Axis (Top 15%) | XGBoost ID | XGBoost OOD | ResMLP ID | ResMLP OOD | OOD $\Delta$ (XGB / MLP) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `toggle_switch` | `n1` | 0.9571 | 0.9596 | 0.9760 | 0.9748 | +0.0025 / -0.0012 |
| `repressilator` | `n` | 0.9096 | 0.8670 | 0.9034 | 0.8566 | -0.0426 / -0.0468 |
| `i1_ffl` | `fold_X` | 0.8573 | 0.8719 | 0.9480 | 0.9557 | +0.0146 / +0.0077 |
| `auto_activator` | `n` | 0.9752 | 0.9785 | 0.9903 | 0.9658 | +0.0033 / -0.0245 |
| `activator_repressor` | `alpha_A` | 0.5807 | 0.5402 | 0.7281 | 0.7013 | -0.0405 / -0.0268 |
| `burden_toggle` | `kappa_b` | 0.7983 | 0.6653 | 0.7949 | 0.7455 | -0.1330 / -0.0494 |
| `burden_repressilator` | `kappa_b` | 0.7356 | 0.4658 | 0.7569 | 0.6491 | -0.2698 / -0.1078 |

> **Evaluation note**: The v0.1.0 table above includes rare numerical-artifact labels (`unconverged_transient`, `diverged`) in Macro-F1, which caps scores on `activator_repressor` and `burden_repressilator`. In `biocircuit_regimes_bench/baselines.py`, `run_classification_baselines(..., exclude_artifacts=True)` now filters artifact classes by default and uses `val`/`ood_val` splits for model selection (set `exclude_artifacts=False` to reproduce raw all-label numbers).

### Baseline 2: Conditional VAE Inverse Design (ODE-Verified)

For each circuit, 256 parameter vectors conditioned on held-out target observables are re-simulated through `diffrax.Kvaerno5` (`float64`) to measure simulator-verified regime success and median relative observable error:

| Circuit ID | Target Regime | Observable | Train Pool | ODE-Verified Success | Median Rel. Error |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `toggle_switch` | `bistable` | `ss_separation` | 16,691 | 99.22% | 11.35% |
| `repressilator` | `sustained_oscillation` | `osc_period` | 44,506 | 99.61% | 3.20% |
| `i1_ffl` | `adaptation_pulse` | `peak_amplitude` | 13,745 | 97.66% | 46.10% |
| `auto_activator` | `bistable` | `ss_separation` | 19,789 | 99.61% | 2.76% |
| `activator_repressor` | `sustained_oscillation` | `osc_period` | 2,422 | 93.75% | 8.47% |
| `burden_toggle` | `bistable` | `ss_separation` | 13,105 | 99.22% | 13.76% |
| `burden_repressilator` | `sustained_oscillation` | `osc_period` | 25,748 | 94.53% | 4.35% |

### Stochastic Robustness Sub-Benchmark (35,000 SDE Runs)

Each circuit includes 5,000 stratified parameterizations integrated with multiplicative noise ($\sigma = 0.08$, 8 Brownian paths, `VirtualBrownianTree` + `ReversibleHeun`, `dt = 0.05`):

| Circuit ID | Samples | Mean Tail-Dispersion Frac. (`sde_switching_fraction`) | Mean Between-Rep. CV |
| :--- | :---: | :---: | :---: |
| `toggle_switch` | 5,000 | 0.5738 | 0.6901 |
| `repressilator` | 5,000 | 0.5269 | *Requires finite mask* |
| `i1_ffl` | 5,000 | 0.5497 | 0.7014 |
| `auto_activator` | 5,000 | 0.5098 | 1.2787 |
| `activator_repressor` | 5,000 | 0.4943 | 1.3973 |
| `burden_toggle` | 5,000 | 0.3953 | 0.6612 |
| `burden_repressilator` | 5,000 | 0.4417 | 0.5402 |

> **SDE caveats**:
> 1. Column `sde_switching_fraction` computes the fraction of replicates whose tail mean deviates by `> 30%` from the ensemble median tail mean. On bistable circuits this captures noise-induced switching; on monostable low-baseline circuits (e.g., `i1_ffl`) it reflects demographic noise dispersion rather than multistable switching.
> 2. In `repressilator_sde.parquet`, a few high-$\alpha$ fixed-step (`dt = 0.05`) paths overflowed to `Inf`, making the raw arithmetic mean of `sde_between_rep_cv` infinite. Filter `np.isfinite(sde_between_rep_cv)` or aggregate by median.

---

## 3. Repository Structure & Usage

```text
biocircuit_regimes_bench/
├── circuits.py          # 7 ODE systems, smooth positivity guard, analytical formulas
├── sampler.py           # Scrambled Sobol (SciPy) + pure-Python Halton fallback
├── solver.py            # JAX + Diffrax float64 ODE/SDE vectorized batch solvers
├── classifier.py        # Regime classifier, FFT oscillation test, Jacobian stability
├── splits.py            # Stratified ID (80/10/10) and upper-15% OOD parameter splits
├── baselines.py         # XGBoost, ResMLP, cVAE inverse design, evaluation helper
└── reference_sim.py     # Pure-Python RK45 solver for local verification
tests/
└── verify_bifurcations.py  # 6 analytical bifurcation checkpoints + local smoke test
notebooks/
└── colab_a100_run.ipynb    # Reproducible Colab A100 generation & baseline notebook
scripts/
├── build_colab_notebook.py # Regenerates notebooks/colab_a100_run.ipynb from package
└── plot_phase_diagrams.py  # Exports PNG + PDF figures from results/ and Parquet shards
results/
├── dataset_summary.json
├── baselines_summary.json
└── sde_summary.json
```

### Install & Local Verification

```bash
pip install -e ".[data]"               # Core package + data/plotting deps
python3 tests/verify_bifurcations.py   # Runs 6 analytical checks (stdlib only)
```

### Load Parquet & Evaluate Predictions

```python
import pandas as pd
from biocircuit_regimes_bench.baselines import evaluate_regime_predictions

df = pd.read_parquet("data/burden_repressilator.parquet")
train_df = df[df["split_ood"] == "ood_train"]
ood_test = df[df["split_ood"] == "ood_test"]

# After generating predictions `y_pred` on ood_test:
# metrics = evaluate_regime_predictions(ood_test["regime_label"], y_pred, exclude_artifacts=True)
```

### Export Figures

```bash
# Summary figures (Fig 2–4) using bundled results/
python3 scripts/plot_phase_diagrams.py --results-dir ./results --out-dir ./figures

# Include 2D phase-diagram grid (Fig 1) when local Parquet shards are present
python3 scripts/plot_phase_diagrams.py --results-dir ./results --data-dir ./data --out-dir ./figures
```

---

## 4. Solver Configuration

- **ODE solver**: `diffrax.Kvaerno5` in IEEE `float64` (`jax_enable_x64=True`), `PIDController(pcoeff=0.3, icoeff=0.3, rtol=1e-6, atol=1e-8, dtmin=1e-7)`, `max_steps=32768`, endpoint Jacobians via `jax.jacfwd`.
- **Analytical verification**: Passed 6/6 boundary checks (`tests/verify_bifurcations.py`): Toggle pitchfork, Elowitz–Leibler Hopf, I1-FFL closed-form steady state ($1.34 \times 10^{-8}$ rel. err.) & pulse adaptation, Auto-Activator saddle-node & $n=2$ cusp, 2D Activator–Repressor trace/det Hopf, and host-burden growth-arrest collapse.

## License

Code is licensed under the [MIT License](LICENSE). Dataset Parquet shards and figures are licensed under **CC-BY-4.0**.
