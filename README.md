# Biocircuit-Regimes-Bench

**English** | [简体中文](README_ZH.md)

[![Dataset: Hugging Face](https://img.shields.io/badge/Dataset-Hugging%20Face-FFD21E.svg)](https://huggingface.co/datasets/sun-equinox/biocircuit-regimes-bench)
[![License: PolyForm Noncommercial 1.0.0](https://img.shields.io/badge/Code%20License-PolyForm%20NC%201.0-B91C1C.svg)](LICENSE)
[![Data License: CC BY-NC-SA 4.0](https://img.shields.io/badge/Data%20License-CC%20BY--NC--SA%204.0-D97706.svg)](https://creativecommons.org/licenses/by-nc-sa/4.0/)
[![Precision: float64](https://img.shields.io/badge/Precision-IEEE%20float64-0284C7)](#4-solver-configuration)

**Biocircuit-Regimes-Bench** is a SciML benchmark dataset for synthetic biological circuit dynamical phase diagrams, bifurcation classification, trajectory surrogates, host-resource burden collapse, and ODE-verified inverse parameter design.

It contains **560,000 deterministic `float64` multi-initial-condition ODE parameterizations** (7 circuits $\times$ 80,000 scrambled Sobol samples) with 64-point `float32` trajectories and **35,000 Itô Chemical Langevin SDE evaluations** (7 circuits $\times$ 5,000 samples $\times$ 8 Brownian replicates = 280,000 paths, **100.0% finite**), paired with analytical bifurcation unit checks and reference SciML baselines. Parameter sampling follows the log-parameter operational regime framing of Liu, Ren & Xiao (*bioRxiv*, Jan 2026, *Evaluating valid parameter regimes for biocircuits*).

---

## 1. Dataset Summary (v0.2.0)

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

### Matched-Domain Host-Burden Erosion (`results/burden_erosion_matched.json`)

Because `burden_toggle` and `burden_repressilator` omit asymmetry parameters (`gamma2`, `delta`) and include basal + growth dilution decay (`0.1 + mu` / `0.1*beta + mu`), cross-circuit totals confound model structure with burden. Stratifying strictly inside each 80,000-sample burden shard against its near-zero load slice ($\kappa_b, c_r < 0.005$) isolates pure host-resource erosion:

| Circuit (Target Regime) | Stratum ($\kappa_b$) | $N$ | Target Regime Frac. | Burden Collapse Frac. | Rel. Erosion vs. Near-Zero |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `burden_toggle` (`bistable`) | Near-zero ref ($\kappa_b, c_r < 0.005$) | 5,362 | 27.64% | 0.00% | 0.00% |
| `burden_toggle` (`bistable`) | Low load ($<0.005$) | 20,717 | 23.42% | 0.00% | -15.26% |
| `burden_toggle` (`bistable`) | Mild load ($0.005\text{–}0.02$) | 17,847 | 23.91% | 0.00% | -13.48% |
| `burden_toggle` (`bistable`) | Moderate load ($0.02\text{–}0.1$) | 20,717 | 22.71% | 5.78% | -17.83% |
| `burden_toggle` (`bistable`) | **High load ($\ge 0.1$)** | 20,719 | **12.34%** | **42.70%** | **-55.37%** |
| `burden_repressilator` (`sustained_oscillation`) | Near-zero ref ($\kappa_b, c_r < 0.005$) | 5,368 | 66.30% | 1.45% | 0.00% |
| `burden_repressilator` (`sustained_oscillation`) | Low load ($<0.005$) | 20,718 | 57.49% | 0.46% | -13.29% |
| `burden_repressilator` (`sustained_oscillation`) | Mild load ($0.005\text{–}0.02$) | 17,846 | 53.02% | 5.49% | -20.03% |
| `burden_repressilator` (`sustained_oscillation`) | Moderate load ($0.02\text{–}0.1$) | 20,717 | 38.55% | 22.07% | -41.85% |
| `burden_repressilator` (`sustained_oscillation`) | **High load ($\ge 0.1$)** | 20,719 | **13.64%** | **62.94%** | **-79.43%** |

*Overall matched-domain functional volume erosion across the full burden box: **-25.92%** for `burden_toggle` and **-39.32%** for `burden_repressilator`.*

---

## 2. Reference Baselines

### Baseline 1: Physical-Regime Classification (ID vs. OOD-Parameter Extrapolation)

Evaluated with `exclude_artifacts=True` (filtering rare `diverged` / `unconverged_transient` numerical artifacts) and validation early stopping on `val` / `ood_val` (`results/baselines_v02_summary.json`, Macro-F1; raw v0.1 all-label numbers remain in `results/baselines_summary.json`):

| Circuit ID | OOD Axis (Top 15%) | XGBoost ID | XGBoost OOD | ResMLP ID | ResMLP OOD | OOD $\Delta$ (XGB / MLP) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `toggle_switch` | `n1` | 0.9592 | 0.9613 | 0.9803 | 0.9729 | +0.0021 / -0.0074 |
| `repressilator` | `n` | 0.9701 | 0.9190 | 0.9736 | 0.9123 | -0.0511 / -0.0613 |
| `i1_ffl` | `fold_X` | 0.8635 | 0.8764 | 0.9585 | 0.9613 | +0.0129 / +0.0028 |
| `auto_activator` | `n` | 0.9765 | 0.9780 | 0.9928 | 0.9928 | +0.0015 / +0.0000 |
| `activator_repressor` | `alpha_A` | 0.8396 | 0.7827 | 0.9202 | 0.9207 | -0.0569 / +0.0005 |
| `burden_toggle` | `kappa_b` | 0.8159 | 0.6667 | 0.8295 | 0.7678 | **-0.1492 / -0.0617** |
| `burden_repressilator` | `kappa_b` | 0.9262 | 0.5887 | 0.9606 | 0.8159 | **-0.3375 / -0.1447** |

*Key finding*: On physical regimes, high-burden OOD extrapolation produces a sharp generalization gap between axis-aligned trees and smooth neural architectures—XGBoost drops **-33.75 Macro-F1 pts** on `burden_repressilator` (`0.9262 -> 0.5887`) versus **-14.47 pts** for ResMLP (`0.9606 -> 0.8159`).

### Baseline 2: Conditional VAE Inverse Design (ODE-Verified)

For each circuit, 256 parameter vectors conditioned on held-out target observables are re-simulated through `diffrax.Kvaerno5` (`float64`) to measure simulator-verified regime success and median relative observable error (`results/baselines_summary.json`):

| Circuit ID | Target Regime | Observable | Train Pool | ODE-Verified Success | Median Rel. Error |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `toggle_switch` | `bistable` | `ss_separation` | 16,691 | 99.22% | 11.35% |
| `repressilator` | `sustained_oscillation` | `osc_period` | 44,506 | 99.61% | 3.20% |
| `i1_ffl` | `adaptation_pulse` | `peak_amplitude` | 13,745 | 97.66% | 46.10% |
| `auto_activator` | `bistable` | `ss_separation` | 19,789 | 99.61% | 2.76% |
| `activator_repressor` | `sustained_oscillation` | `osc_period` | 2,422 | 93.75% | 8.47% |
| `burden_toggle` | `bistable` | `ss_separation` | 13,105 | 99.22% | 13.76% |
| `burden_repressilator` | `sustained_oscillation` | `osc_period` | 25,748 | 94.53% | 4.35% |

### Baseline 3: 64-Point Neural Trajectory Surrogate (ID vs. OOD)

A lightweight ResMLP + Conv1D neural operator predicts the 64-point primary observable trace in `log1p` space directly from circuit parameters (`results/baselines_v02_summary.json`, validation-selected on `val` / `ood_val`):

| Circuit ID | ID `log1p` RMSE | OOD `log1p` RMSE | ID Median Rel. $L_2$ | OOD Median Rel. $L_2$ | ID Pearson $r$ | OOD Pearson $r$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `toggle_switch` | 0.1012 | 0.1455 | 0.0666 | 0.0970 | 0.6858 | 0.2700 |
| `repressilator` | 0.7307 | 0.8926 | **0.5332** | **0.6466** | 0.4586 | 0.3762 |
| `i1_ffl` | 0.0286 | 0.0389 | 0.1158 | 0.1540 | 0.7333 | 0.7045 |
| `auto_activator` | 0.1203 | 0.1410 | 0.1966 | 0.5084 | 0.6496 | 0.3985 |
| `activator_repressor` | 0.1130 | 0.1939 | **0.5000** | **0.4558** | 0.6007 | 0.6156 |
| `burden_toggle` | 0.1269 | 0.2467 | 0.0916 | 0.1447 | 0.7635 | 0.8576 |
| `burden_repressilator` | 0.7401 | 0.8672 | **0.5237** | **0.6029** | 0.4282 | 0.6525 |

*Key finding*: While monotonic and pulse circuits reach `0.067–0.116` ID median relative $L_2$, limit-cycle oscillators (`repressilator`, `burden_repressilator`, `activator_repressor`) suffer severe phase-drift error (`0.50–0.53` ID, `0.60–0.65` OOD), motivating phase-aware neural operators and neural ODEs.

### Stochastic Robustness Sub-Benchmark (35,000 Itô SDE Runs, v0.2)

Each circuit includes 5,000 stratified parameterizations integrated with multiplicative Itô Chemical Langevin noise ($\sigma = 0.08$, 8 Brownian replicates, `VirtualBrownianTree` + `diffrax.Euler()` Euler–Maruyama in `float64`, `results/sde_v02_summary.json`):

| Circuit ID | `dt` | Finite Rate | Tail Dispersion Frac. | Bistable Basin Switching | Median Between-Rep. CV | Mean Between-Rep. CV |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `toggle_switch` | 0.010 | **100.0%** | 0.94% | 2.54% | 0.0049 | 0.0303 |
| `repressilator` | 0.005 | **100.0%** | 0.22% | — *(phase spread)* | 0.0160 | 0.0283 |
| `i1_ffl` | 0.010 | **100.0%** | 1.72% | **0.00%** | 0.0369 | 0.0593 |
| `auto_activator` | 0.010 | **100.0%** | 4.51% | 2.34% | 0.0407 | 0.1114 |
| `activator_repressor` | 0.005 | **100.0%** | 5.26% | **7.40%** | 0.0678 | 0.1244 |
| `burden_toggle` | 0.010 | **100.0%** | 2.15% | 2.92% | 0.0116 | 0.0481 |
| `burden_repressilator` | 0.005 | **100.0%** | **8.18%** | — *(phase spread)* | 0.0206 | 0.1249 |

*Key findings & v0.2 solver note*:
- Switching from `diffrax.ReversibleHeun()` (v0.1, which exhibited a parasitic root $r_2 = -(1 + \frac{1}{2} h\lambda)$ growing as $e^{\lambda T/2}$ on dissipative ODEs) to Itô Euler–Maruyama (`diffrax.Euler()`) yields **100.0% finite trajectories** across all 280,000 Brownian paths.
- Host burden amplifies demographic noise: `burden_toggle` median CV rises **2.4$\times$** (`0.0049 -> 0.0116`) and bistable basin switching increases (`2.54% -> 2.92%`), while `burden_repressilator` tail dispersion jumps **37$\times$** (`0.22% -> 8.18%`).
- On `bistable` subsets, `sde_basin_switching_rate` measures true cross-basin transitions (`0.00%` on monostable `i1_ffl`, `2.34%–7.40%` on bistable switches); on limit-cycle oscillators (`repressilator`, `burden_repressilator`), end-window state clustering captures Brownian phase desynchronization rather than multistable switching (`mean_basin_switching_rate_all` = 0.2308 / 0.1300).

---

## 3. Repository Structure & Usage

```text
biocircuit_regimes_bench/
├── circuits.py          # Extensible circuit registry + 7 built-in ODEs & analytical formulas
├── sampler.py           # Scrambled Sobol (SciPy) + pure-Python Halton fallback
├── solver.py            # JAX + Diffrax float64 ODE (Kvaerno5) & Itô SDE (Euler) solvers
├── classifier.py        # Regime classifier, FFT oscillation test, Jacobian stability
├── splits.py            # Stratified ID (80/10/10) and upper-15% OOD parameter splits
├── baselines.py         # XGBoost, ResMLP, cVAE inverse design, 64-pt trajectory surrogate
├── analysis.py          # Strictly matched-domain host-burden erosion analysis
└── reference_sim.py     # Pure-Python RK45 solver for local verification
tests/
├── verify_bifurcations.py  # 6 analytical bifurcation checkpoints + local smoke test
└── test_v02_upgrades.py    # Unit tests for custom circuit registry & burden erosion
notebooks/
├── colab_a100_run.ipynb    # Full from-scratch 560k ODE + 35k SDE + baselines notebook
└── colab_v02_eval.ipynb    # Fast (~1-3 CU, resume-safe) v0.2 evaluation & SDE refresh
scripts/
├── build_colab_notebook.py     # Regenerates colab_a100_run.ipynb
├── build_v02_eval_notebook.py  # Regenerates colab_v02_eval.ipynb
└── plot_phase_diagrams.py      # Exports PNG + PDF figures from results/ and Parquet shards
results/
├── dataset_summary.json
├── baselines_summary.json        # v0.1 all-label Baseline 1 + cVAE Baseline 2
├── baselines_v02_summary.json    # v0.2 physical-regime Baseline 1 + 64-pt Surrogate Baseline 3
├── burden_erosion_matched.json   # v0.2 strictly matched-domain burden erosion
├── sde_v02_summary.json          # v0.2 100%-finite Itô Euler-Maruyama SDE summary
└── sde_summary.json              # v0.1 legacy SDE summary (superseded by sde_v02_summary.json)
README.md / README_ZH.md          # English & Simplified Chinese documentation
DATASET_CARD.md / DATASET_CARD_ZH.md  # Hugging Face English & Simplified Chinese dataset cards
```

### Install & Local Verification

```bash
git clone https://github.com/sun-equinox/Biocircuit-Regimes-Bench.git
cd Biocircuit-Regimes-Bench
pip install -e ".[data]"
python3 tests/verify_bifurcations.py
python3 -m unittest tests/test_v02_upgrades.py
```

### Register a Custom Circuit

```python
from biocircuit_regimes_bench import CircuitSpec, ParamSpec, register_circuit

register_circuit(
    spec=CircuitSpec(
        circuit_id="linear_decay",
        family_name="Custom",
        display_name="Linear Decay",
        state_names=("x",),
        observable_idx=0,
        params=(
            ParamSpec("alpha", 1.0, 10.0, "log", "Production rate"),
            ParamSpec("gamma", 0.5, 2.0, "log", "Degradation rate"),
        ),
        t_max=40.0, n_eval=120, n_ics=2, ood_param="alpha",
        has_burden=False, is_step_response=False,
        equations_latex=("dx/dt = alpha - gamma * x",),
        analytical_note="Unique steady state x* = alpha / gamma.",
    ),
    ic_fn=lambda p: [[0.1], [2.0 * p[0] / p[1]]],
    python_rhs_fn=lambda y, p: [p[0] - p[1] * y[0]],
    jax_rhs_factory=lambda: (lambda t, y, p: p[0] - p[1] * y),
)
```

### Load Dataset & Evaluate Predictions

```python
from datasets import load_dataset
from biocircuit_regimes_bench.baselines import evaluate_regime_predictions
from biocircuit_regimes_bench.analysis import compute_matched_domain_burden_erosion

ds = load_dataset("sun-equinox/biocircuit-regimes-bench", "burden_repressilator")
df = ds["train"].to_pandas()
erosion = compute_matched_domain_burden_erosion(df, target_regime="sustained_oscillation")
```

### Export Figures

```bash
# Summary figures (Fig 2–6) using bundled results/
python3 scripts/plot_phase_diagrams.py --results-dir ./results --out-dir ./figures

# Include 2D phase-diagram grid (Fig 1) when local Parquet shards are present
python3 scripts/plot_phase_diagrams.py --results-dir ./results --data-dir ./data --out-dir ./figures
```

---

## 4. Solver Configuration

- **ODE solver**: `diffrax.Kvaerno5` in IEEE `float64` (`jax_enable_x64=True`), `PIDController(pcoeff=0.3, icoeff=0.3, rtol=1e-6, atol=1e-8, dtmin=1e-7)`, `max_steps=32768`, endpoint Jacobians via `jax.jacfwd`.
- **SDE solver (v0.2)**: `diffrax.Euler()` (Itô Euler–Maruyama) with `VirtualBrownianTree`, `dt = 0.005` (`repressilator`, `burden_repressilator`, `activator_repressor`) and `dt = 0.01` (all others), IEEE `float64`, **100.0% finite** across 280,000 paths.
- **Analytical verification**: Passed 6/6 boundary checks (`tests/verify_bifurcations.py`): Toggle pitchfork, Elowitz–Leibler Hopf, I1-FFL closed-form steady state ($1.34 \times 10^{-8}$ rel. err.) & pulse adaptation, Auto-Activator saddle-node & $n=2$ cusp, 2D Activator–Repressor trace/det Hopf, and host-burden growth-arrest collapse.

## License

- **Code**: [PolyForm Noncommercial License 1.0.0](LICENSE) (`PolyForm-Noncommercial-1.0.0`) — permitted for academic, educational, personal, and non-commercial research use only.
- **Dataset Parquet shards, summary JSONs & figures**: **CC-BY-NC-SA-4.0** (Attribution-NonCommercial-ShareAlike 4.0 International).
- *Future releases may be re-licensed under more permissive terms (e.g., MIT / CC-BY-4.0) by the copyright holder (`sun-equinox`) once revisions are finalized.*
